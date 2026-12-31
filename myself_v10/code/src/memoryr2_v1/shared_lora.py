"""Four-role, fixed-budget LoRA for the Qwen2 decoder used by Memory-R2."""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file, save_file

WRITERS = ("extractor", "matcher", "manager")
ROLES = (*WRITERS, "qa_reranker")
FORMAT = "memoryr2-joint-v1"


def truncate_lora(a, b, rank):
    """Best rank-k approximation of B @ A, without forming a dense delta."""
    if rank == a.shape[0]:
        return a, b, 0.0
    qb, rb = torch.linalg.qr(b.float(), mode="reduced")
    qa, ra = torch.linalg.qr(a.float().T, mode="reduced")
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    root = s[:rank].sqrt()
    left = (qb @ u[:, :rank]) * root
    right = root[:, None] * (vh[:rank] @ qa.T)
    # Keep a trainable direction even when the source B was initialized to zero.
    right[root == 0] = a[:rank].float()[root == 0]
    discarded = s[rank:].square().sum() / s.square().sum().clamp_min(1e-30)
    return right, left, float(discarded)


class Patch(nn.Module):
    def __init__(self, linear, rank, scale):
        super().__init__()
        self.scale = scale
        self.a = nn.Linear(linear.in_features, rank, bias=False, dtype=torch.float32)
        self.b = nn.Linear(rank, linear.out_features, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.b.weight)
        # Frozen SFT reference used to keep RL updates close to the warm start.
        # These buffers are excluded from the trainable parameter budget.
        self.register_buffer("reference_a", torch.zeros_like(self.a.weight), persistent=False)
        self.register_buffer("reference_b", torch.zeros_like(self.b.weight), persistent=False)
        self.has_reference = False

    def forward(self, x):
        return self.b(self.a(x if torch.is_autocast_enabled() else x.to(self.a.weight.dtype))) * self.scale

    def reference_forward(self, x):
        value = x if torch.is_autocast_enabled() else x.to(self.reference_a.dtype)
        return F.linear(F.linear(value, self.reference_a), self.reference_b) * self.scale

    @torch.no_grad()
    def snapshot_reference(self):
        self.reference_a.copy_(self.a.weight)
        self.reference_b.copy_(self.b.weight)
        self.has_reference = True


class JointLinear(nn.Module):
    def __init__(self, linear, spec):
        super().__init__()
        self.base = linear
        self.role = None
        self.reference_mode = False
        self.private = nn.ModuleDict({
            role: Patch(linear, spec["private_rank"], spec["scale"]) for role in ROLES
        })
        self.shared = Patch(linear, spec["shared_rank"], spec["scale"]) if spec["shared_rank"] else None

    def forward(self, x):
        y = self.base(x)
        if self.role is None:
            return y
        if self.reference_mode:
            delta = self.private[self.role].reference_forward(x)
            # The reference policy must include the shared patch as well.  A
            # warmup checkpoint can contain useful shared behavior, and
            # anchoring only the private SFT path would silently discard it.
            if self.shared is not None:
                delta = delta + self.shared.reference_forward(x)
            return y + delta.to(y.dtype)
        delta = self.private[self.role](x)
        if self.shared is not None:
            delta = delta + self.shared(x)
        return y + delta.to(y.dtype)


def _source_spec(path):
    data = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    unsupported = ("rank_pattern", "alpha_pattern", "use_rslora", "use_dora", "lora_bias",
                   "modules_to_save", "fan_in_fan_out", "layers_to_transform", "lora_dropout")
    if (data.get("peft_type") != "LORA" or data.get("bias") != "none"
            or any(data.get(k) for k in unsupported) or not isinstance(data["target_modules"], list)):
        raise ValueError(f"Expected plain, uniform, dropout-free PEFT LoRA at {path}")
    rank = int(data["r"])
    return dict(source_rank=rank, scale=float(data["lora_alpha"]) / rank,
                targets=sorted(data["target_modules"]))


def _token_scores(head, hidden, labels):
    return -F.cross_entropy(head(hidden).float(), labels, reduction="none")


class JointQwen(nn.Module):
    """Only one base model per GPU. DDP sees one shared patch and four private paths."""
    def __init__(self, base, spec):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.spec = spec
        r, p, s = spec["source_rank"], spec["private_rank"], spec["shared_rank"]
        if (not 0 < p <= r or s < 0 or len(ROLES) * p + s > len(ROLES) * r
                or spec["logit_block"] < 1 or not math.isfinite(spec["scale"]) or spec["scale"] <= 0):
            raise ValueError("Invalid joint ranks, scale or logit block, or original LoRA budget exceeded")
        self.layers = {}
        for name, layer in list(base.named_modules()):
            parent, _, target = name.rpartition(".")
            if target in spec["targets"] and isinstance(layer, nn.Linear):
                if not name.startswith("model.layers.") or min(layer.weight.shape) < r:
                    raise ValueError(f"Unsupported Qwen projection {name}")
                patch = JointLinear(layer, spec)
                setattr(base.get_submodule(parent), target, patch)
                self.layers[name] = patch
        if not self.layers or {n.split(".")[-1] for n in self.layers} != set(spec["targets"]):
            raise ValueError("Missing Qwen target projections")
        unit = sum(m.base.in_features + m.base.out_features for m in self.layers.values())
        self.budget = dict(original=unit * len(ROLES) * r, private_per_role=unit * p,
                           shared=unit * s, active_per_role=unit * (p + s),
                           deployed=unit * (len(ROLES) * p + s))
        if sum(t.numel() for t in self.parameters() if t.requires_grad) != self.budget["deployed"]:
            raise ValueError("Unexpected trainable parameters")
        self.set_adapter("extractor")

    @classmethod
    @torch.no_grad()
    def from_roles(cls, base, config):
        paths = {role: Path(config[f"{role}_sft"]) for role in ROLES}
        specs = [_source_spec(path) for path in paths.values()]
        if any(item != specs[0] for item in specs):
            raise ValueError("All four source adapters must have matching targets, ranks and scaling")
        joint = config["joint_memory"]
        model = cls(base, dict(**specs[0], private_rank=int(joint["private_rank"]),
                               shared_rank=int(joint["shared_rank"]), logit_block=int(joint["logit_block"])))
        errors = {}
        for role, path in paths.items():
            weights = load_file(str(path / "adapter_model.safetensors"), device="cpu")
            discarded = []
            for name, layer in model.layers.items():
                prefix = f"base_model.model.{name}."
                a, b = [weights.pop(prefix + f"lora_{part}.weight") for part in ("A", "B")]
                r = model.spec["source_rank"]
                if (a.shape != (r, layer.base.in_features) or b.shape != (layer.base.out_features, r)
                        or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
                    raise ValueError(f"Invalid LoRA tensors for {role} {name}")
                if r == model.spec["private_rank"]:
                    error = 0.0
                else:
                    a, b, error = truncate_lora(a, b, model.spec["private_rank"])
                layer.private[role].a.weight.copy_(a)
                layer.private[role].b.weight.copy_(b)
                discarded.append(error)
            if weights:
                raise ValueError(f"Unexpected weights at {path}: {list(weights)[:3]}")
            errors[role] = sum(discarded) / len(discarded)
        model.budget["mean_discarded_energy_fraction"] = errors
        model.snapshot_reference()
        return model

    def add_read_gate(self):
        """Clone the rank-8 reranker once before DDP registration. No shared tensors."""
        from copy import deepcopy
        if self.spec["shared_rank"] or self.spec["private_rank"] != 8 or self.budget.get("read_gate"):
            raise ValueError("The read gate requires independent rank-8 sources")
        self.requires_grad_(False)
        for layer in self.layers.values():
            layer.private["read_gate"] = deepcopy(layer.private["qa_reranker"]).requires_grad_(True)
        self.budget["read_gate"] = self.budget["private_per_role"]
        self.budget["deployed_with_gate"] = self.budget["deployed"] + self.budget["read_gate"]

    def set_adapter(self, role):
        if role is not None and role not in ROLES and not (role=="read_gate" and self.budget.get("read_gate")):
            raise ValueError(f"Unknown joint role {role}")
        self.role = role
        for layer in self.layers.values():
            layer.role = role

    def set_reference_mode(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and any(
                not layer.private[role].has_reference or (layer.shared is not None and not layer.shared.has_reference)
                for layer in self.layers.values() for role in ROLES
        ):
            raise RuntimeError("The SFT reference snapshot has not been initialized.")
        for layer in self.layers.values():
            layer.reference_mode = enabled

    @torch.no_grad()
    def snapshot_reference(self) -> None:
        for layer in self.layers.values():
            if layer.shared is not None:
                layer.shared.snapshot_reference()
            for patch in layer.private.values():
                patch.snapshot_reference()

    @contextmanager
    def disable_adapter(self):
        role = self.role
        reference = any(layer.reference_mode for layer in self.layers.values())
        self.set_adapter(None)
        try:
            yield
        finally:
            self.set_adapter(role)
            self.set_reference_mode(reference)

    def generate(self, **kwargs):
        return self.base.generate(**kwargs)

    def forward(self, input_ids, attention_mask, target_ids=None, *, choice_ids=None):
        # Recompute the frozen vocabulary projection in small blocks on backward.
        hidden = self.base.model(input_ids=input_ids, attention_mask=attention_mask,
                                 use_cache=False, return_dict=True).last_hidden_state
        if choice_ids is not None:
            # Single next-token decision. Project only the two frozen vocabulary rows.
            head = self.base.lm_head
            bias = None if head.bias is None else head.bias.index_select(0, choice_ids)
            return F.linear(hidden[:, -1], head.weight.index_select(0, choice_ids), bias).float()
        hidden = hidden[0, -len(target_ids) - 1:-1]
        block = self.spec["logit_block"]
        scores = []
        for h, labels in zip(hidden.split(block), target_ids.split(block), strict=True):
            if torch.is_grad_enabled():
                scores.append(checkpoint(_token_scores, self.base.lm_head, h, labels, use_reentrant=False))
            else:
                scores.append(_token_scores(self.base.lm_head, h, labels))
        return torch.cat(scores)

    def adapter_tensors(self):
        return {k: v for k, v in self.named_parameters() if ".private." in k or ".shared." in k}

    def save_joint(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.adapter_tensors().items()},
                  str(path / "adapter_model.safetensors"))
        (path / "joint.json").write_text(json.dumps(dict(format=FORMAT, spec=self.spec,
                                                        budget=self.budget), indent=2), encoding="utf-8")

    @classmethod
    @torch.no_grad()
    def load_joint(cls, base, path):
        data = json.loads((path / "joint.json").read_text(encoding="utf-8"))
        if data["format"] != FORMAT:
            raise ValueError("Unsupported joint checkpoint")
        model = cls(base, data["spec"])
        saved_budget = data.get("budget", {})
        for key in ("original", "private_per_role", "shared", "active_per_role", "deployed"):
            if key in saved_budget and int(saved_budget[key]) != int(model.budget[key]):
                raise ValueError(f"Joint checkpoint budget mismatch for {key}")
        weights = load_file(str(path / "adapter_model.safetensors"), device="cpu")
        params = model.adapter_tensors()
        if params.keys() != weights.keys():
            raise ValueError("Incomplete or incompatible joint checkpoint")
        for name, value in weights.items():
            if value.shape != params[name].shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid joint tensor {name}")
            params[name].copy_(value)
        # A warmup checkpoint is the reference policy for the following RL
        # phase.  The reference buffers are intentionally not trainable.
        model.snapshot_reference()
        return model
