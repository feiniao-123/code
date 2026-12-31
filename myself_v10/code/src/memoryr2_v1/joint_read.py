"""Compare read actions on a single unchanged memory, with a frozen answerer."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from random import Random

from .branching import local_branch_advantages
from .prompts import pack_answer_context
from .qa_reranker import pack_reranker_prompt, qa_reranker_candidates, rank_selection


def training_questions(questions, epoch, budget):
    # Interleave strata proportionally over a full cycle. No rank-dependent RNG.
    groups = defaultdict(list)
    for q in questions:
        if not q.get("has_complete_evidence") or q["category"] == 5 or not str(q.get("answer") or "").strip():
            continue
        cross = len({s.split(":", 1)[0] for s in q.get("evidence_ids", [])}) > 1
        groups[q["category"], cross].append(q["qa_sign"])
    schedule = []
    for key, items in groups.items():
        items.sort()
        Random(str(key)).shuffle(items)
        schedule.extend((Fraction(2*i + 1, 2*len(items)), sign) for i, sign in enumerate(items))
    if not schedule:
        return set()
    schedule.sort()
    offset = (epoch - 1) * budget % len(schedule)
    return {sign for _, sign in (schedule[offset:] + schedule[:offset])[:budget]}


def read_question(trainer, question, memory, records, reward_weight, chunk_sign, terminal):
    policy = trainer.policy
    settings = trainer.config["joint_memory"]
    limit = int(trainer.config["max_prompt_tokens"])
    text, sign = question["question"], question["qa_sign"]
    ranked = qa_reranker_candidates(memory, text, trainer.qa_top_k,
                                    trainer.config.get("qa_reranker_candidate_method", "hybrid"))
    ids, candidates = pack_reranker_prompt(policy.tokenizer, text, ranked, limit, trainer.qa_top_k)
    train = bool(candidates and sign in trainer.read_train_ids and reward_weight > 0)
    count = settings["read_samples"] if train else 1
    stage = "terminal" if terminal else "session"
    group = f"{memory.sample_id}:global:{chunk_sign}:qa_reranker:{stage}:{sign}"
    samples, scores, outcomes = [], [], []
    responses = {}
    for index in range(count):
        ordered, selected, valid = ranked, [], None
        if candidates:
            action = policy.sample(
                "qa_reranker", ids, f"{group}:{index}", group, stochastic=train,
                metadata={"chunk_sign": chunk_sign, "branch_replay": index > 0,
                          "candidate_pool_ids": [r["memory_id"] for r in candidates],
                          "exploration_temperature": trainer.exploration_temperature(
                              getattr(trainer, "current_epoch", 1)
                          )},
            )
            ordered, selected, valid = rank_selection(
                ranked, candidates, action.metadata["completion_text"], trainer.qa_top_k,
            )
        prompt, visible = pack_answer_context(policy.tokenizer, text, ordered, limit,
                                             top_k=trainer.qa_top_k, answer_format=trainer.qa_answer_format)
        key = tuple(r["memory_id"] for r in visible)
        if key not in responses:
            responses[key] = policy.answer_ids_batch([prompt])[0]
        row = trainer._score_question(question, memory, visible, responses[key], mark=False)
        if index == 0:
            primary = row
            primary.update(qa_prompt_tokens=len(prompt), reranker_selected_ids=selected,
                           reranker_valid_selection=valid, read_samples=count)
        if train:
            action.selected_memory_ids = set(selected)
            action.metadata["invalid_action"] = not valid
            if valid:
                for component, field in (("read_answer", "answer_reward"), ("read_citation", "citation_reward"),
                                         ("read_context", "retrieval_reward"),
                                         ("read_cross_session", "cross_session_reward")):
                    trainer._add_reward(action, component, reward_weight * row.get(field, 0.0))
            else:
                # The fallback is useful to the reader, but was not chosen by this action.
                trainer._add_reward(action, "format_error", -float(trainer.weights["format_error"]))
            if valid and trainer.config.get("v10"):
                # Credit only the explicit selection, never the unselected fallback.
                gold=set(question.get("evidence_ids",[]))
                def sources(records):
                    return {s["dia_id"] for r in records for s in r["sources"]}
                available=sources(candidates)&gold
                if available:
                    hits=sources([r for r in candidates if r["memory_id"] in selected])&gold
                    f1=2*len(hits)/(len(available)+len(sources([r for r in candidates if r["memory_id"] in selected])))
                    action.metadata["candidate_advantage"]=reward_weight*.08*(2*f1-1)
            samples.append(action)
            scores.append(action.reward)
            outcomes.append((valid, key))
    if train:
        advantages = local_branch_advantages(
            scores, outcomes, weight=0.0, value_scale=1.0,
            std_floor=float(trainer.weights.get("reward_std_floor", 0.1)),
            clip=float(trainer.weights.get("advantage_clip", 2.0)),
        )
        for sample, result in zip(samples, advantages, strict=True):
            if sample.metadata["invalid_action"]:
                result["advantage"] = min(0.0, result["advantage"])
            sample.metadata.update(branch_comparison_mode="local_read", branch_comparison_samples=count,
                                   branch_outcome_count=len(set(outcomes)), local_branch_advantage=result["advantage"])
        records.extend(samples)
        trainer.read_train_ids.discard(sign)
    # Only the on-trajectory action can change citation counts or credit the writers.
    memory.mark_citations(list(set(primary["citations"]) & set(primary["retrieved_memory_ids"])))
    trainer._assign_question_reward(primary, records, reward_weight)
    return primary
