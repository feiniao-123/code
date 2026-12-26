from collections import Counter
from memoryr2_v1.write_feedback import (candidate_quality, historical_feedback,
                                        manager_options, shared_schedule)
from prepare_memory_role_sft import make_case, SCENARIOS


def test_only_high_confidence_candidate_labels():
    fact = dict(fact_text="Ann feeds her dogs.")
    same_name = dict(memory_id="a", fact_text="Ann travels with friends.", similarity=0.1)
    distant = dict(memory_id="b", fact_text="Bob works abroad.", similarity=0.1)
    assert candidate_quality(fact, [same_name], ["a"]) == 0
    assert candidate_quality(fact, [distant], ["b"]) == -1
    assert candidate_quality(fact, [dict(fact, memory_id="m")], []) == -1


def test_expiry_and_unconfirmed_expiry():
    for scenario in SCENARIOS:
        for case in ("delete_expired", "noop_expiry", "update_room", "update_confirmed"):
            row = make_case("s", scenario, 16, case)
            ids = row["selected_memory_ids"]
            assert manager_options(row["fact"], [], "ADD") == ["NOOP"]
            assert ("DELETE" in manager_options(row["fact"], ids, "ADD")) == (case == "delete_expired")
            target = row["manager_target"]
            if target["operation"] == "UPDATE":
                assert target["fact"] == row["fact"]["fact"]
                assert bool(target["keep_source_dia_ids"]) == (case == "update_confirmed")


def test_rare_can_win_or_lose():
    history = Counter(ADD=8)
    for v in (-1, 0, 1):
        result = historical_feedback(history, ["ADD", "UPDATE", None], [0, v, 3], .05, .5)
        assert result[0]["adjustment"] == result[2]["adjustment"] == 0
        delta = result[1]["adjustment"]
        assert delta * v > 0 if v else delta == 0
        assert abs(delta) <= .05


def test_shared_quota_preserves_low_volume_roles():
    flags = shared_schedule(["manager"] * 100 + ["matcher", "extractor", "qa_reranker"], .25)
    assert sum(flags[:100]) == 25 and all(flags[100:])
