"""A pairwise LLM judge as an Opik metric: which of two answers is better?

Opik's built-in judges (Hallucination, AnswerRelevance, GEval, the test-suite
LLMJudge) score one answer. This one compares two, using the MT-Bench pair-v2
judge prompt (FastChat, Apache-2.0) with the tie option removed. It sits on
Opik's model layer, so `model="ollama_chat/gpt-oss:20b"` or
`model="anthropic/claude-opus-5-5"` works the same way it does on the built-ins.
"""

import re
import threading
from typing import Any, Optional

from opik.evaluation.metrics import base_metric, score_result
from opik.evaluation.models import models_factory

SYSTEM_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the responses provided by two AI "
    "assistants to the user question displayed below. You should choose the assistant that follows the "
    "user's instructions and answers the user's question better. Your evaluation should consider factors "
    "such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their "
    "responses. Begin your evaluation by comparing the two responses and provide a short explanation. "
    "Avoid any position biases and ensure that the order in which the responses were presented does not "
    "influence your decision. Do not allow the length of the responses to influence your evaluation. Do "
    "not favor certain names of the assistants. Be as objective as possible. After providing your "
    'explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A '
    'is better, "[[B]]" if assistant B is better. You must pick one; there is no tie option.'
)

USER_TEMPLATE = (
    "[User Question]\n{question}\n\n"
    "[The Start of Assistant A's Answer]\n{answer_a}\n[The End of Assistant A's Answer]\n\n"
    "[The Start of Assistant B's Answer]\n{answer_b}\n[The End of Assistant B's Answer]"
)

_VERDICT = re.compile(r"\[\[\s*([AB])\s*\]\]")


def parse_verdict(text: Optional[str]) -> Optional[str]:
    """The last [[A]] or [[B]] in the judge's reply, or None if there isn't one."""
    found = _VERDICT.findall(text or "")
    return found[-1] if found else None


class PairwiseJudge(base_metric.BaseMetric):
    """Scores 1.0 when the judge prefers answer A, 0.0 when it prefers B.

    The verdict ("A", "B" or None when the reply had no verdict) is in
    `metadata["verdict"]`; token usage and cost are summed in `self.usage`.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        name: str = "pairwise_judge",
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        timeout: Optional[float] = None,
        track: bool = True,
        project_name: Optional[str] = None,
    ):
        super().__init__(name=name, track=track, project_name=project_name)
        model_kwargs: dict[str, Any] = {}
        if temperature is not None:
            model_kwargs["temperature"] = temperature
        if seed is not None:
            model_kwargs["seed"] = seed
        if timeout is not None:
            model_kwargs["timeout"] = timeout  # Opik's default is 60s per call, short for a 20B model on a laptop
        # model=None falls back to Opik's default judge (openai/gpt-5-nano in 2.2.155).
        self._model = models_factory.get(model_name=model, track=track, **model_kwargs)
        self.model_name = self._model.model_name
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
        self._lock = threading.Lock()

    def score(self, question: str, answer_a: str, answer_b: str, **ignored_kwargs: Any) -> score_result.ScoreResult:
        response = self._model.generate_provider_response(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(question=question, answer_a=answer_a, answer_b=answer_b)},
            ]
        )
        text = response.choices[0].message.content or ""
        self._add_usage(response)
        verdict = parse_verdict(text)
        if verdict is None:
            return score_result.ScoreResult(
                name=self.name, value=0.0, reason=text[-1000:], scoring_failed=True, metadata={"verdict": None}
            )
        return score_result.ScoreResult(
            name=self.name,
            value=1.0 if verdict == "A" else 0.0,
            reason=_explanation(text),
            metadata={"verdict": verdict},
        )

    def _add_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        cost = 0.0
        try:
            cost = float((getattr(response, "_hidden_params", None) or {}).get("response_cost") or 0.0)
        except (TypeError, ValueError):
            pass
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            self.usage["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
            self.usage["cost_usd"] += cost


def _explanation(text: str) -> str:
    """The judge's explanation without the trailing verdict, trimmed for display."""
    cut = text.rfind("[[")
    body = (text[:cut] if cut > 0 else text).strip()
    return body if len(body) <= 1500 else body[:1500] + "..."
