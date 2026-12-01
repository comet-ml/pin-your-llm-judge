"""The smallest complete example: a local LLM judge, checked against human labels in Opik.

    ollama pull gemma3:4b
    uv run quickstart.py

20 answer pairs where human experts picked a winner (MT-Bench, CC-BY-4.0).
A judge running on your laptop picks a winner too, and Opik logs it as an
experiment so you can read every verdict next to the human one.
"""

import opik
from opik.evaluation import evaluate

from judgekit.pairwise import PairwiseJudge
from judgekit.pin import pinned
from judgekit.run import AgreesWithHuman, load_rows, opik_dataset
from judgekit.settings import load_settings

MODEL = "ollama_chat/gemma3:4b"  # in judges.lock.json; pinned() stops on a local model that isn't

load_settings()  # first, so the pin check, the judge and Opik all use the same settings

# The Opik part: a judge pinned to a model that can't be retired, temperature 0 and a fixed seed.
judge = PairwiseJudge(model=pinned(MODEL), temperature=0, seed=42, timeout=300, project_name="pin-your-llm-judge-quickstart")

rows = load_rows("data/mt_bench_human_160.jsonl", limit=20)
dataset = opik_dataset(opik.Opik(project_name="pin-your-llm-judge-quickstart"), "mt-bench-human-quickstart", rows)


def task(item: dict) -> dict:
    result = judge.score(question=item["question"], answer_a=item["answer_a"], answer_b=item["answer_b"])
    return {"verdict": result.metadata["verdict"], "reason": result.reason}


result = evaluate(
    dataset=dataset,
    task=task,
    scoring_metrics=[AgreesWithHuman()],
    experiment_name="quickstart-gemma3-4b",
    project_name="pin-your-llm-judge-quickstart",
    experiment_config={"judge_model": MODEL, "temperature": 0, "seed": 42},
    task_threads=4,
)

scores = [s.value for t in result.test_results for s in t.score_results if s.name == "agrees_with_human"]
print(f"\n{MODEL} agreed with the human experts on {sum(scores):.0f} of {len(scores)} pairs.")
print("In Opik, open the project pin-your-llm-judge-quickstart > Experiments > quickstart-gemma3-4b to read each verdict and the reason.")
opik.flush_tracker()
