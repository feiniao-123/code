from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import encode_chat_prompt, trim_prompt_ids
from .qa_reranker import RESPONSE_TOKENS
from .shared_lora import JointQwen, ROLES, WRITERS as ROLE_NAMES


def lora_config(config):
    from peft import LoraConfig
    return LoraConfig(
        r=int(config["lora_rank"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        target_modules=list(config["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )


@torch.no_grad()
def generate_answers(model, tokenizer, prompt_ids, device, batch_size, max_new_tokens):
    """Generate independently for each left-padded question in a small batch."""
    answers = []
    with model.disable_adapter(), torch.autocast(device_type=device.type, dtype=torch.float16):
        for offset in range(0, len(prompt_ids), batch_size):
            batch = prompt_ids[offset:offset + batch_size]
            width = max(map(len, batch))
            input_ids = torch.full(
                (len(batch), width), tokenizer.pad_token_id, dtype=torch.long, device=device,
            )
            attention_mask = torch.zeros_like(input_ids)
            for row, ids in enumerate(batch):
                input_ids[row, -len(ids):] = torch.tensor(ids, dtype=torch.long, device=device)
                attention_mask[row, -len(ids):] = 1
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                synced_gpus=False,
            )
            answers.extend(tokenizer.batch_decode(outputs[:, width:], skip_special_tokens=True))
    return answers


@dataclass
class ActionRecord:
    action_id: str
    group_key: str
    role: str
    prompt_ids: list[int]
    completion_ids: list[int]
    old_log_probs: list[float]
    reference_log_probs: list[float] = field(default_factory=list)
    valid: bool = True
    reward: float = 0.0
    source_dia_ids: set[str] = field(default_factory=set)
    fact_id: str = ""
    selected_memory_ids: set[str] = field(default_factory=set)
    affected_memory_ids: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)


class MultiRolePolicy:
    def __init__(self, config: dict[str, Any], accelerator: Any):
        self.config = config
        self.accelerator = accelerator
        self.device = accelerator.device
        self.max_prompt_tokens = int(config["max_prompt_tokens"])
        self.max_response_tokens = int(config["max_response_tokens"])
        self.max_total_tokens = self.max_prompt_tokens + self.max_response_tokens
        self.qa_batch_size = int(config.get("qa_batch_size", 2))
        if self.qa_batch_size < 1:
            raise ValueError("qa_batch_size must be at least 1.")

        model_path = config["model_name_or_path"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=bool(config.get("local_files_only", False)),
            use_fast=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            local_files_only=bool(config.get("local_files_only", False)),
        )
        base.config.use_cache = False
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

        self.joint = bool(config.get("joint_memory"))
        self.roles = ROLES if self.joint else ROLE_NAMES
        if self.joint:
            # Eight processes doing small QR/SVDs should not each claim every CPU core.
            threads = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                warmup = config.get("joint_warmup")
                if warmup:
                    self.model = JointQwen.load_joint(base, Path(warmup))
                else:
                    self.model = JointQwen.from_roles(base, config)
            finally:
                torch.set_num_threads(threads)
            self.budget = self.model.budget
        else:
            self._load_writers(base, config)
        if config.get("v7"):
            self.model.add_read_gate()
        elif config.get("retention_training"):
            if not self.joint or self.model.spec["shared_rank"]:
                raise ValueError("Retention training needs independent joint adapters")
            for name, parameter in self.model.named_parameters():
                parameter.requires_grad_(".private.manager." in name or
                                         (bool(config.get("duo")) and ".private.matcher." in name))
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.shared_params = [p for name, p in self.model.named_parameters()
                              if self.joint and ".shared." in name and p.requires_grad]
        self.grad_samples = {}
        self.grad_steps = {}
        self.grad_previous = {}
        self.grad_cosines = {}
        self.grad_interval = int(config.get("joint_memory", {}).get("gradient_sample_interval", 8))
        if self.shared_params:
            shared_ids = {id(p) for p in self.shared_params}
            trainable = [
                {"params": [p for p in trainable if id(p) not in shared_ids]},
                {"params": self.shared_params, "lr": float(config["learning_rate"])
                 * float(config["joint_memory"].get("shared_lr_scale", 1.0))},
            ]
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=float(config["learning_rate"]),
            weight_decay=float(config.get("weight_decay", 0.0)),
            eps=1e-8,
        )
        self.model, self.optimizer = accelerator.prepare(self.model, self.optimizer)
        self._set_adapter("extractor")

    def _load_writers(self, base, config):
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(
            base, config["extractor_sft"], adapter_name="extractor", is_trainable=True,
        )
        if matcher_sft := config.get("matcher_sft"):
            self.model.load_adapter(matcher_sft, adapter_name="matcher", is_trainable=True)
        else:
            self.model.add_adapter("matcher", lora_config(config))
        self.model.load_adapter(config["manager_sft"], adapter_name="manager", is_trainable=True)
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_("lora_" in name)
            if parameter.requires_grad:
                parameter.data = parameter.data.float()

    def _unwrapped(self):
        return self.accelerator.unwrap_model(self.model)

    def _set_adapter(self, role: str) -> None:
        if role not in self.roles:
            raise ValueError(f"Unknown policy role {role!r}.")
        self._unwrapped().set_adapter(role)
        if self.joint:
            return
        # Keep DDP's registered trainable parameter set stable across role switches.
        for name, parameter in self._unwrapped().named_parameters():
            if "lora_" in name:
                parameter.requires_grad_(True)

    def encode_prompt(self, text: str) -> list[int]:
        token_ids = encode_chat_prompt(self.tokenizer, text)
        return trim_prompt_ids(token_ids, self.max_prompt_tokens)

    def _completion_inputs(
        self, prompt_ids: list[int], completion_ids: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        completion_ids = completion_ids[: self.max_response_tokens]
        max_prompt_length = max(1, self.max_total_tokens - len(completion_ids))
        prompt_ids = prompt_ids[-max_prompt_length:]
        if not prompt_ids:
            prompt_ids = [self.tokenizer.bos_token_id or self.tokenizer.eos_token_id]
        full_ids = prompt_ids + completion_ids
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)
        return input_ids, attention_mask, completion_ids

    def _response_log_probs(
        self, prompt_ids: list[int], completion_ids: list[int], with_grad: bool,
        *, reference: bool = False,
    ) -> torch.Tensor:
        input_ids, attention_mask, completion_ids = self._completion_inputs(
            prompt_ids, completion_ids
        )
        target_ids = torch.tensor(completion_ids, dtype=torch.long, device=self.device)
        context = torch.enable_grad() if with_grad else torch.no_grad()
        model = self.model if with_grad else self._unwrapped()
        unwrapped = self._unwrapped()
        reference_was_enabled = False
        if reference and self.joint:
            reference_was_enabled = any(
                layer.reference_mode for layer in unwrapped.layers.values()
            )
            unwrapped.set_reference_mode(True)
        try:
            with context, self.accelerator.autocast():
                if self.joint:
                    return model(input_ids=input_ids, attention_mask=attention_mask, target_ids=target_ids)
                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    logits_to_keep=len(completion_ids) + 1,
                )
                logits = output.logits[0, :-1].float()
                return F.log_softmax(logits, dim=-1).gather(
                    dim=-1, index=target_ids[:, None]
                ).squeeze(-1)
        finally:
            if reference and self.joint:
                unwrapped.set_reference_mode(reference_was_enabled)

    def sample(
        self,
        role: str,
        prompt: str | list[int],
        action_id: str,
        group_key: str,
        valid: bool = True,
        metadata: dict[str, Any] | None = None,
        stochastic: bool = True,
    ) -> ActionRecord:
        self._set_adapter(role)
        prompt_ids = self.encode_prompt(prompt) if isinstance(prompt, str) else prompt
        if not prompt_ids or len(prompt_ids) > self.max_prompt_tokens:
            raise ValueError("Empty or oversized role prompt")
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)
        unwrapped = self._unwrapped()
        unwrapped.eval()
        with torch.no_grad(), self.accelerator.autocast():
            sample_temperature = float((metadata or {}).get("exploration_temperature", 1.0))
            if not 0.05 <= sample_temperature <= 2.0:
                raise ValueError("exploration_temperature must be between 0.05 and 2.0")
            output_ids = unwrapped.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=(1 if (metadata or {}).get("cycle_digit") else
                                min(RESPONSE_TOKENS, self.max_response_tokens) if role == "qa_reranker"
                                else self.max_response_tokens),
                do_sample=stochastic,
                temperature=sample_temperature if stochastic else None,
                top_p=1.0 if stochastic else None,
                top_k=0 if stochastic else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
                synced_gpus=False,
            )[0]
        completion_ids = output_ids[len(prompt_ids) :].tolist()
        if self.tokenizer.eos_token_id in completion_ids:
            eos_position = completion_ids.index(self.tokenizer.eos_token_id)
            completion_ids = completion_ids[: eos_position + 1]
        old_log_probs = (
            self._response_log_probs(prompt_ids, completion_ids, with_grad=False).float().cpu().tolist()
            if stochastic and completion_ids else []
        )
        anchor_weight = float(self.config.get("joint_memory", {}).get("sft_anchor_weight", 0.0))
        reference_log_probs = (
            self._response_log_probs(prompt_ids, completion_ids, with_grad=False, reference=True)
            .float().cpu().tolist()
            if stochastic and anchor_weight > 0 and self.joint and completion_ids else []
        )
        self.model.train()
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        if hasattr(prompt,"resolve"):
            metadata=dict(metadata or {},local_output=completion_text)
            try:
                completion_text=prompt.resolve(completion_text)
            except ValueError as error:
                metadata.update(invalid_action=True,local_error=str(error))
                completion_text='{"operation":"INVALID"}' if role=="manager" else "{}"
        return ActionRecord(
            action_id=action_id,
            group_key=group_key,
            role=role,
            prompt_ids=prompt_ids,
            completion_ids=completion_ids,
            old_log_probs=old_log_probs,
            reference_log_probs=reference_log_probs,
            valid=valid,
            metadata={
                **(metadata or {}),
                "completion_text": completion_text,
                "prompt_token_count": len(prompt_ids),
            },
        )

    def answer(self, prompt: str) -> str:
        return self.answer_batch([prompt])[0]

    def answer_batch(self, prompts: list[str]) -> list[str]:
        return self.answer_ids_batch([self.encode_prompt(prompt) for prompt in prompts])

    def answer_ids_batch(self, prompt_ids: list[list[int]]) -> list[str]:
        unwrapped = self._unwrapped()
        was_training = unwrapped.training
        unwrapped.eval()
        try:
            return generate_answers(
                unwrapped, self.tokenizer, prompt_ids,
                self.device, self.qa_batch_size, int(self.config["max_answer_tokens"]),
            )
        finally:
            unwrapped.train(was_training)

    @torch.no_grad()
    def future_logprob(self, prompt_ids, targets, mask):
        model = self._unwrapped()
        was_training = model.training
        model.eval()
        try:
            with model.disable_adapter():
                scores = self._response_log_probs(prompt_ids, targets, with_grad=False)
                return float(scores[torch.tensor(mask, dtype=torch.bool, device=self.device)].mean())
        finally:
            model.train(was_training)

    @torch.no_grad()
    def _sample_shared_gradients(self, role):
        if not self.shared_params or not self.accelerator.is_main_process or self.grad_interval <= 0:
            return
        step = self.grad_steps.get(role, 0)
        self.grad_steps[role] = step + 1
        if step % self.grad_interval:
            return
        # DDP already averaged these gradients. Do not change the scaler or GPU buffers.
        scaler = getattr(self.accelerator, "scaler", None)
        scale = scaler.get_scale() if scaler is not None else 1.0
        grads = [p.grad for p in self.shared_params]
        if any(g is None for g in grads):
            return
        norms = torch.stack([g.norm() for g in grads])
        norm = float(norms.norm()) / scale
        if not 0 < norm < float("inf"):
            return
        self.grad_samples.setdefault(role, []).append(norm)
        # Compare a small strided sample to the last sample from each other role.
        vec = torch.cat([g.flatten()[::64] for g in grads]).cpu()
        if not vec.norm():
            return
        vec = F.normalize(vec, dim=0)
        for other, previous in self.grad_previous.items():
            if other != role:
                pair = "/".join(sorted((role, other)))
                self.grad_cosines.setdefault(pair, []).append(float(vec @ previous))
        self.grad_previous[role] = vec

    def gradient_summary(self):
        result = {
            "sample_count": {r: len(v) for r, v in self.grad_samples.items()},
            "mean_norm": {r: sum(v) / len(v) for r, v in self.grad_samples.items()},
            "sampled_cosine": {k: sum(v) / len(v) for k, v in self.grad_cosines.items()},
        }
        self.grad_samples.clear()
        self.grad_steps.clear()
        self.grad_previous.clear()
        self.grad_cosines.clear()
        return result

    def update_action(self, role: str, record: ActionRecord | None, advantage: float, *, update_shared=True) -> float:
        self._set_adapter(role)
        if record is None or not record.completion_ids or advantage == 0.0:
            # Other ranks may have a real action. Use the same adapter and a
            # minimal forward so DDP sees a matching backward pass.
            eos = self.tokenizer.eos_token_id
            prompt_ids, completion_ids, old_scores = [eos], [eos], [0.0]
            advantage = 0.0
        else:
            prompt_ids, completion_ids = record.prompt_ids, record.completion_ids
            old_scores = record.old_log_probs

        with self.accelerator.accumulate(self.model):
            current = self._response_log_probs(prompt_ids, completion_ids, with_grad=True)
            old = torch.tensor(old_scores, dtype=torch.float32, device=self.device)
            ratio = (current - old).clamp(-20.0, 20.0).exp()
            clip = float(self.config["clip_epsilon"])
            objective = torch.minimum(
                ratio * advantage,
                ratio.clamp(1.0 - clip, 1.0 + clip) * advantage,
            )
            loss = -objective.mean()
            anchor_weight = float(self.config.get("joint_memory", {}).get("sft_anchor_weight", 0.0))
            if (advantage != 0 and record is not None and anchor_weight > 0 and record.reference_log_probs
                    and len(record.reference_log_probs) == len(completion_ids)):
                reference = torch.tensor(record.reference_log_probs, dtype=torch.float32, device=self.device)
                # This sampled-token penalty is a low-memory approximation of a
                # KL anchor. It keeps the RL policy near the SFT warm start
                # without constructing a full vocabulary distribution.
                anchor_loss = (current - reference).square().mean()
                loss = loss + anchor_weight * anchor_loss
                record.metadata["sft_anchor_loss"] = float(anchor_loss.detach().item())
            if self.config.get("v10") and record is not None and advantage:
                # Direct PPO derivative w.r.t. log probability, excluding the reference term.
                active=(ratio<=1+clip) if advantage>0 else (ratio>=1-clip)
                record.metadata["policy_signal"]=float((active*ratio.detach()*advantage).mean())
            self.accelerator.backward(loss)
            if update_shared:
                self._sample_shared_gradients(role)
            else:
                for param in self.shared_params:
                    param.grad = None
            self.optimizer.step()
            self.shared_stepped = bool(update_shared and self.shared_params and self.accelerator.sync_gradients
                                       and not self.accelerator.optimizer_step_was_skipped)
            self.optimizer.zero_grad(set_to_none=True)
        return float(loss.detach().item())

    def save_adapters(self, output_dir: str | Path) -> None:
        self.accelerator.wait_for_everyone()
        if self.joint:
            if self.accelerator.is_main_process:
                self._unwrapped().save_joint(Path(output_dir) / "joint")
            self.accelerator.wait_for_everyone()
            return
        from peft import get_peft_model_state_dict
        state_dict = self.accelerator.get_state_dict(self.model)
        if self.accelerator.is_main_process:
            unwrapped = self._unwrapped()
            for role in ROLE_NAMES:
                role_dir = Path(output_dir) / role
                role_dir.mkdir(parents=True, exist_ok=True)
                adapter_state = get_peft_model_state_dict(
                    unwrapped,
                    state_dict=state_dict,
                    adapter_name=role,
                )
                adapter_state = {
                    key: value.detach().cpu().contiguous()
                    for key, value in adapter_state.items()
                }
                save_file(adapter_state, str(role_dir / "adapter_model.safetensors"))
                unwrapped.peft_config[role].save_pretrained(role_dir)
        self.accelerator.wait_for_everyone()
