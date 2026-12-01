"""Run one judge over a human-labeled set as an Opik experiment."""

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

import opik
from opik.evaluation import evaluate
from opik.evaluation.metrics import base_metric, score_result

from .pairwise import SYSTEM_PROMPT, USER_TEMPLATE, PairwiseJudge
from .pin import is_ollama

FIELDS = ("pair_id", "question_id", "category", "question", "model_a", "model_b", "answer_a", "answer_b", "human_winner")


def load_rows(path: str | Path, limit: Optional[int] = None) -> list[dict]:
    # Not splitlines(): it also splits on characters such as U+2028, which JSON text can contain. utf-8-sig also reads plain UTF-8.
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").split("\n") if line.strip()]
    check_rows(rows)
    if limit and limit < len(rows):
        # an even spread across the file, not the first N rows
        rows = [rows[i * len(rows) // limit] for i in range(limit)]
    return rows


def check_rows(rows: list[dict]) -> None:
    """Stop before any judge runs if a label would be skipped or counted wrong."""
    seen: set = set()
    if not rows:
        raise ValueError("the data file has no rows")
    for n, r in enumerate(rows, 1):
        missing = [k for k in ("id", "question", "answer_a", "answer_b", "human_winner") if k not in r]
        if missing:
            raise ValueError(f"row {n} is missing {', '.join(missing)}")
        if not isinstance(r["id"], str):
            raise ValueError(f'row {n}: id must be text, such as "12", not {r["id"]!r}')  # saved runs turn other ids into text
        for k in ("question", "answer_a", "answer_b"):
            if not isinstance(r[k], str):
                raise ValueError(f"row {n}: {k} must be text, not {r[k]!r}")
        if r["human_winner"] not in ("A", "B"):
            raise ValueError(f"row {n}: human_winner must be A or B, not {r['human_winner']!r}")
        if r["id"] in seen:
            raise ValueError(f"row {n}: id {r['id']!r} is used more than once")
        seen.add(r["id"])


def data_fingerprint(rows: list[dict]) -> str:
    """Changes if any pair or label does."""
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]


def what_was_tested(model: str, rows: list[dict], digest: Optional[str], seed: int = 42, temperature: float = 0.0) -> dict:
    """Saved with each run, so a run is only reused for the same model, weights, pairs, prompt and settings."""
    local = is_ollama(model)
    prompt = hashlib.sha256((SYSTEM_PROMPT + USER_TEMPLATE).encode()).hexdigest()[:16]
    return {"model": model, "ollama_digest": digest, "pairs": len(rows), "data": data_fingerprint(rows), "prompt": prompt,
            "temperature": temperature if local else None, "seed": seed if local else None}


class DifferentPairsError(ValueError):
    pass


def _pair(item: dict) -> str:
    """What the judge sees in a pair, plus its id and label."""
    return json.dumps([item.get(k) for k in ("pair_id", "question", "answer_a", "answer_b", "human_winner")])


def _to_item(row: dict) -> dict:
    return {**{k: row[k] for k in FIELDS if k in row}, "pair_id": row["id"]}


def opik_dataset(client: opik.Opik, name: str, rows: list[dict]) -> Any:
    """Create (or reuse) an Opik dataset that holds exactly these pairs.

    Opik's evaluate() judges every item in a dataset. Look for other pairs before adding any, so a
    refused file doesn't change the dataset, then check again.
    """
    dataset = client.get_or_create_dataset(name=name, description="Human-labeled answer pairs")
    wanted = {_pair(item): item for item in map(_to_item, rows)}
    existing = [_pair(item) for item in dataset.get_items()]
    problem = DifferentPairsError(
        f"the Opik dataset '{name}' doesn't match your pairs (it may have older ones, or two first runs may have "
        "filled it at once). Use a new dataset name: --dataset-name in check_judge.py, or change it in quickstart.py.")
    if len(existing) != len(set(existing)) or set(existing) - set(wanted):
        raise problem
    new = [item for key, item in wanted.items() if key not in set(existing)]
    if new:
        dataset.insert(new)
    if sorted(_pair(item) for item in dataset.get_items()) != sorted(wanted):
        raise problem
    return dataset


class AgreesWithHuman(base_metric.BaseMetric):
    """1 when the judge picked the answer the human experts picked, else 0."""

    def __init__(self) -> None:
        super().__init__(name="agrees_with_human", track=False)

    def score(self, verdict: Optional[str] = None, human_winner: Optional[str] = None, **ignored: Any) -> score_result.ScoreResult:
        if verdict is None:
            return score_result.ScoreResult(name=self.name, value=0.0, reason="no verdict in the judge's reply")
        return score_result.ScoreResult(
            name=self.name, value=float(verdict == human_winner), reason=f"judge picked {verdict}, humans picked {human_winner}"
        )


def run_judge(
    model: str,
    dataset: Any,
    rows: list[dict],
    experiment_name: str,
    project_name: str,
    threads: int = 4,
    seed: Optional[int] = 42,
    temperature: Optional[float] = 0.0,
    config: Optional[dict] = None,
) -> dict:
    """Judge every pair in `rows`; return verdicts by pair id, usage and wall time."""
    local = is_ollama(model)
    judge = PairwiseJudge(
        model=model,
        temperature=temperature if local else None,  # current Claude models reject a temperature
        seed=seed if local else None,
        timeout=300 if local else None,
        project_name=project_name,
    )
    verdicts: dict[str, Optional[str]] = {}
    reasons: dict[str, str] = {}
    lock = threading.Lock()

    errors: list[str] = []
    judged: list[str] = []  # every pair Opik gave the judge
    window: list[float] = []  # time of every judge call's start and end

    def task(item: dict) -> dict:
        with lock:
            window.append(time.time())
            judged.append(_pair(item))
        try:
            result = judge.score(question=item["question"], answer_a=item["answer_a"], answer_b=item["answer_b"])
            verdict, reason = (result.metadata or {}).get("verdict"), result.reason
        except Exception as e:  # a failed call is a missing verdict, not a crashed run
            verdict, reason = None, f"judge call failed: {type(e).__name__}: {str(e)[:300]}"
            with lock:
                errors.append(item["pair_id"])
        with lock:
            verdicts[item["pair_id"]] = verdict
            reasons[item["pair_id"]] = reason
            window.append(time.time())
        return {"verdict": verdict, "reason": reason}

    started = time.time()
    evaluate(
        dataset=dataset,
        task=task,
        scoring_metrics=[AgreesWithHuman()],
        experiment_name=experiment_name,
        project_name=project_name,
        experiment_config={
            "judge_model": model,
            "temperature": temperature if local else None,
            "seed": seed if local else None,
            **(config or {}),
        },
        task_threads=threads,
        verbose=0,
    )
    if sorted(judged) != sorted(_pair(_to_item(r)) for r in rows):  # for example, another run changed the dataset
        raise DifferentPairsError("the pairs judged in this run weren't exactly the ones in your file")
    # judge_seconds: first call start to last call end. seconds also includes sending everything to Opik.
    return {"verdicts": verdicts, "reasons": reasons, "usage": dict(judge.usage), "errors": errors,
            "judge_seconds": round(max(window) - min(window), 1) if window else 0.0,
            "seconds": round(time.time() - started, 1)}
