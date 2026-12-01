"""Score production traces with your pinned local judge: an Opik online evaluation rule.

    uv run online_rule.py --project my-app
    uv run online_rule.py --project my-app --model gpt-oss:20b --ollama-url http://host.docker.internal:11434/v1

It adds Ollama as an AI provider in your Opik workspace (once) and creates one
LLM-as-a-judge rule on the project that scores a sample of new traces with that
model. Opik calls Ollama itself, so the URL must be one the Opik server can
reach: a self-hosted Opik in Docker reaches your laptop at host.docker.internal;
Opik Cloud needs a public URL. Opik calls the model by tag, so keep
`python -m judgekit.pin verify` running on the machine that serves Ollama.
"""

import argparse
import sys

import opik

from judgekit.settings import load_settings

PROVIDER_NAME = "ollama"
DEFAULT_URL = "http://host.docker.internal:11434/v1"
RULE_NAME = "pinned judge: answer is correct and on topic"
PROMPT = """You review one answer an assistant gave in production.

Mark it true only if the answer responds to what the user asked, contains no claim you can tell is wrong,
and doesn't ignore an instruction the user gave. Style and length don't matter.

USER INPUT:
{{input}}

ANSWER:
{{output}}"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", required=True, help="the Opik project your app logs traces to")
    p.add_argument("--model", default="gpt-oss:20b", help="Ollama model tag (default gpt-oss:20b)")
    p.add_argument("--ollama-url", help=f"Ollama's OpenAI-compatible URL, as the Opik server sees it (default for a new provider: {DEFAULT_URL})")
    p.add_argument("--sampling-rate", type=float, default=1.0, help="share of new traces to score (default 1.0)")
    args = p.parse_args()
    load_settings()

    from opik.rest_api.types import (
        AutomationRuleEvaluatorWrite_LlmAsJudge,
        LlmAsJudgeCodeWrite,
        LlmAsJudgeMessageWrite,
        LlmAsJudgeModelParametersWrite,
        LlmAsJudgeOutputSchemaWrite,
    )

    rest = opik.Opik().rest_client
    project_id = rest.projects.retrieve_project(name=args.project).id  # first, so a mistyped project changes nothing
    model_id = f"custom-llm/{PROVIDER_NAME}/{args.model}"  # how Opik names a model from a named provider

    keys = rest.llm_provider_key.find_llm_provider_keys().content or []
    existing = [k for k in keys if k.provider == "ollama" and k.provider_name == PROVIDER_NAME]
    if existing:
        current = existing[0].base_url or ""
        if args.ollama_url and args.ollama_url.rstrip("/") != current.rstrip("/"):
            print(f"stopped: Opik's '{PROVIDER_NAME}' provider already uses {current or 'no URL'}, not {args.ollama_url}. "
                  "Change it under Configuration > AI Providers, then run this again. No rule was created.", file=sys.stderr)
            return 2
        models = (existing[0].configuration or {}).get("models", "")
        if model_id not in models.split(","):
            print(f"Ollama provider '{PROVIDER_NAME}' exists without {args.model}. Add it under Configuration > AI Providers.", file=sys.stderr)
            return 2
    else:
        url = args.ollama_url or DEFAULT_URL
        rest.llm_provider_key.store_llm_provider_api_key(
            provider="ollama", provider_name=PROVIDER_NAME, base_url=url, configuration={"models": model_id}
        )
        print(f"added AI provider: Ollama at {url} with {args.model}")

    rest.automation_rule_evaluators.create_automation_rule_evaluator(
        request=AutomationRuleEvaluatorWrite_LlmAsJudge(
            name=RULE_NAME,
            project_ids=[project_id],
            sampling_rate=args.sampling_rate,
            enabled=True,
            action="evaluator",
            code=LlmAsJudgeCodeWrite(
                model=LlmAsJudgeModelParametersWrite(name=model_id, temperature=0.0),
                messages=[LlmAsJudgeMessageWrite(role="USER", content=PROMPT)],
                variables={"input": "input", "output": "output"},
                schema_=[LlmAsJudgeOutputSchemaWrite(name="correct_and_on_topic", type="BOOLEAN",
                                                     description="true if the answer is correct and responds to the user")],
            ),
        )
    )
    print(f"created rule '{RULE_NAME}' on project '{args.project}' with {model_id}; new traces get a correct_and_on_topic score")
    return 0


if __name__ == "__main__":
    sys.exit(main())
