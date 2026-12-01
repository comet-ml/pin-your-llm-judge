import json

import pytest

from judgekit import agreement as ag
from judgekit import pin
from judgekit.pairwise import parse_verdict
from judgekit.run import load_rows


def test_parse_verdict_takes_the_last_one():
    assert parse_verdict("A is longer, but... Final verdict: [[B]]") == "B"
    assert parse_verdict("I first thought [[A]] but on reflection [[B]]") == "B"
    assert parse_verdict("[[ A ]]") == "A"
    assert parse_verdict("no verdict here") is None
    assert parse_verdict(None) is None


def test_agreement_counts_missing_verdicts_as_misses():
    labels = {"1": "A", "2": "B", "3": "A", "4": "B"}
    verdicts = {"1": "A", "2": "B", "3": None, "4": "A"}
    a = ag.agreement(verdicts, labels)
    assert (a["n"], a["agree"], a["no_verdict"]) == (4, 2, 1)
    assert a["rate"] == 0.5
    assert a["picked_a"] == 0.5
    assert 0 < a["ci95"][0] < 0.5 < a["ci95"][1] < 1


def test_kappa_perfect_and_chance():
    assert ag.kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == pytest.approx(1.0)
    assert ag.kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]) == pytest.approx(0.0)


def test_flips_between_judges():
    f = ag.flips({"1": "A", "2": "B", "3": "A"}, {"1": "A", "2": "A", "3": "B"})
    assert (f["n"], f["changed"]) == (3, 2)
    assert f["ids"] == ["2", "3"]


def test_expert_agreement_uses_every_vote_pair():
    rows = [
        {"human_vote_winners": ["x", "x", "y"]},  # 3 pairs, 1 agrees
        {"human_vote_winners": ["x", "x"]},  # 1 pair, agrees
        {"human_vote_winners": ["x"]},  # single vote: skipped
    ]
    e = ag.expert_agreement(rows)
    assert (e["items"], e["vote_pairs"], e["agree"]) == (2, 4, 2)


def test_win_rates():
    rows = [{"id": "1", "model_a": "m1", "model_b": "m2"}, {"id": "2", "model_a": "m2", "model_b": "m1"}]
    w = ag.win_rates(rows, {"1": "A", "2": "A"})
    assert w["m1"]["rate"] == 0.5 and w["m2"]["rate"] == 0.5


FAKE_MODELS = {"gemma3:4b": {"name": "gemma3:4b", "digest": "abc123" * 10, "details": {"parameter_size": "3.9B", "quantization_level": "Q4_K_M"}}}


def test_verify_passes_hosted_models_and_unpinned_local_ones():
    assert pin.verify("anthropic/claude-opus-5-5", {"judges": {}}, FAKE_MODELS) == "anthropic/claude-opus-5-5"
    assert pin.verify("ollama_chat/gemma3:4b", {"judges": {}}, FAKE_MODELS) == "ollama_chat/gemma3:4b"


def test_verify_refuses_a_changed_digest():
    lock = {"judges": {"ollama_chat/gemma3:4b": {"digest": "old" * 20}}}
    with pytest.raises(pin.JudgeDriftError, match="changed"):
        pin.verify("ollama_chat/gemma3:4b", lock, FAKE_MODELS)


def test_verify_accepts_the_pinned_digest():
    lock = {"judges": {"ollama_chat/gemma3:4b": {"digest": "abc123" * 10}}}
    assert pin.verify("ollama_chat/gemma3:4b", lock, FAKE_MODELS) == "ollama_chat/gemma3:4b"


def test_verify_names_a_missing_model():
    with pytest.raises(pin.JudgeDriftError, match="ollama pull gpt-oss:20b"):
        pin.verify("ollama/gpt-oss:20b", {"judges": {}}, FAKE_MODELS)


def test_ollama_tag_defaults_to_latest():
    assert pin.ollama_tag("ollama/llama3.1") == "llama3.1:latest"
    assert pin.ollama_tag("ollama_chat/gpt-oss:20b") == "gpt-oss:20b"


def test_dataset_is_balanced_and_complete():
    rows = load_rows("data/mt_bench_human_160.jsonl")
    assert len(rows) == 160
    assert len({r["id"] for r in rows}) == 160
    assert {r["human_winner"] for r in rows} == {"A", "B"}
    # llama-13b left three coding answers empty; the humans picked the other answer each time
    assert all(r["question"] and (r["answer_a"] or r["answer_b"]) for r in rows)
    assert all(r["human_winner"] == ("B" if not r["answer_a"] else "A") for r in rows if not (r["answer_a"] and r["answer_b"]))
    per_cat = {}
    for r in rows:
        per_cat[r["category"]] = per_cat.get(r["category"], 0) + 1
    assert set(per_cat.values()) == {20}


def test_limit_spreads_across_categories():
    rows = load_rows("data/mt_bench_human_160.jsonl", limit=20)
    assert len(rows) == 20
    assert len({r["category"] for r in rows}) == 8


def test_lockfile_round_trip(tmp_path):
    path = tmp_path / "judges.lock.json"
    pin.save_lock({"judges": {"ollama_chat/x:1b": {"digest": "d"}}}, path)
    assert json.loads(path.read_text())["judges"]["ollama_chat/x:1b"]["digest"] == "d"
    assert pin.load_lock(tmp_path / "missing.json") == {"judges": {}}
