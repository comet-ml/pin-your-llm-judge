"""Rebuild data/mt_bench_human_160.jsonl from the MT-Bench human judgments.

    uv run --with pyarrow python scripts/build_dataset.py

Source: lmsys/mt_bench_human_judgments on Hugging Face (CC-BY-4.0).
Rules: first-turn votes only; group votes by question and model pair; drop tie
votes; keep pairs where one model won a strict majority of the remaining votes;
sample 20 pairs per MT-Bench category with a fixed seed. Answer order (A/B) is
the order the first voter on that pair saw.
"""

import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/main/data/"
FILES = {
    "human": "human-00000-of-00001-25f4910818759289.parquet",
    "gpt4_pair": "gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet",
}
# MT-Bench question ids 81-160, ten per category (FastChat question.jsonl).
CATEGORIES = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]
PER_CATEGORY = 20
SEED = 7
OUT = Path(__file__).resolve().parent.parent / "data" / "mt_bench_human_160.jsonl"


def category(question_id: int) -> str:
    return CATEGORIES[(question_id - 81) // 10]


def load(name: str, cache: Path) -> list[dict]:
    path = cache / FILES[name]
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + FILES[name], path)
    return pq.read_table(path).to_pylist()


def main() -> None:
    cache = Path.home() / ".cache" / "pin-your-llm-judge"
    human = [r for r in load("human", cache) if r["turn"] == 1]
    gpt4 = [r for r in load("gpt4_pair", cache) if r["turn"] == 1]

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in human:
        groups[(r["question_id"], tuple(sorted([r["model_a"], r["model_b"]])))].append(r)

    gpt4_verdict = {}
    for r in gpt4:
        key = (r["question_id"], tuple(sorted([r["model_a"], r["model_b"]])))
        w = r["winner"]
        gpt4_verdict[key] = r[w] if w in ("model_a", "model_b") else w  # "tie" / "tie (inconsistent)"

    candidates = defaultdict(list)
    for key, votes in sorted(groups.items()):
        winners = [v[v["winner"]] for v in votes if v["winner"] in ("model_a", "model_b")]
        if not winners:
            continue
        counts = {m: winners.count(m) for m in set(winners)}
        top = max(counts.values())
        leaders = [m for m, c in counts.items() if c == top]
        if len(leaders) != 1:
            continue  # even split
        first = votes[0]
        a_model, b_model = first["model_a"], first["model_b"]
        human_winner = "A" if leaders[0] == a_model else "B"
        candidates[category(key[0])].append(
            {
                "id": f"q{key[0]}-{a_model}-vs-{b_model}",
                "question_id": key[0],
                "category": category(key[0]),
                "question": first["conversation_a"][0]["content"],
                "model_a": a_model,
                "model_b": b_model,
                "answer_a": first["conversation_a"][1]["content"],
                "answer_b": first["conversation_b"][1]["content"],
                "human_winner": human_winner,
                "human_votes": len(votes),
                "human_nontie_votes": len(winners),
                "human_majority_votes": top,
                # every non-tie vote, as the winning model's name, for expert-vs-expert agreement
                "human_vote_winners": winners,
                "gpt4_2023_verdict": gpt4_verdict.get(key),
            }
        )

    rng = random.Random(SEED)
    rows = []
    for cat in CATEGORIES:
        pool = candidates[cat]
        rows.extend(sorted(rng.sample(pool, PER_CATEGORY), key=lambda r: r["id"]))

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    a_wins = sum(r["human_winner"] == "A" for r in rows)
    print(f"wrote {len(rows)} pairs to {OUT} (human picked A in {a_wins})")
    print({c: len(candidates[c]) for c in CATEGORIES}, "candidates per category")


if __name__ == "__main__":
    main()
