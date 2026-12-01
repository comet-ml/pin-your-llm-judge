# Pin your LLM judge

The hosted models most eval tools use as their default judge are retiring. When the judge changes, its verdicts can change even if your app didn't. This repo runs the judge on an open-weight model you host with Ollama, checks it against human labels before you trust it, and checks any replacement judge before you switch.

| Tool (version checked) | Default judge model | OpenAI shutdown date |
|---|---|---|
| Opik 2.2.155 | `gpt-5-nano` | Dec 11, 2026 |
| autoevals 0.5.0 | `gpt-5-mini` | Dec 11, 2026 |
| Ragas 0.4.4 (`evaluate()` fallback) | `gpt-4o-mini` | Jan 14, 2027 (`gpt-4o-mini-2024-07-18`) |
| DeepEval 4.3.4 | `gpt-5.4` | none listed for the model (EU data residency with fast or priority processing ends Jan 11, 2027) |
| promptfoo 0.126.0 (grader) | `gpt-6-sol` | none listed |

Defaults read from each package's installed source on Nov 23, 2026. On Nov 30, the source on GitHub for Opik 2.3.9 and autoevals 0.6.0 had the same defaults. Dates checked Nov 30 on [OpenAI's deprecations page](https://developers.openai.com/api/docs/deprecations). promptfoo picks its default from the credentials it finds; the one listed is for an OpenAI key.

## Quickstart

Needs [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/download) and an Opik to log to: [self-hosted](https://www.comet.com/docs/opik/self-host/local_deployment?utm_source=github&utm_medium=referral&utm_campaign=pin-your-llm-judge&utm_content=readme) (free, runs on your laptop) or a [free Opik Cloud account](https://www.comet.com/signup?utm_source=github&utm_medium=referral&utm_campaign=pin-your-llm-judge&utm_content=readme). No model API key.

```bash
git clone https://github.com/comet-ml/pin-your-llm-judge.git
cd pin-your-llm-judge
uv sync
uv run opik configure          # once: point it at your Opik (local or cloud)
ollama pull gemma3:4b          # 3.4 GB
uv run quickstart.py
```

It sends 20 answer pairs to `gemma3:4b` running on your machine, asks which answer is better, and compares each verdict with the one human experts gave. Opik logs it as an experiment on the dataset `mt-bench-human-quickstart`, so you can read every verdict and the judge's reason. On an M2 Max, it took about 40 seconds with the model already downloaded, and the judge agreed with the experts on 19 of 20 pairs. That's too few pairs to trust a judge (it scored 72% on all 160), so run the full check next.

## Check a judge before you trust it

```bash
ollama pull gpt-oss:20b
uv run check_judge.py --judge ollama_chat/gpt-oss:20b --judge ollama_chat/gemma3:4b --runs 2 --pin
```

Each judge picks a winner on all 160 pairs, twice, and each run is an Opik experiment on the dataset `mt-bench-human-160`. It writes `runs/<time>/results.md` with:

- how often the judge agreed with the human experts, with a 95% interval and Cohen's kappa
- how often it picked the first answer (a judge with position bias picks A far more than half the time)
- how often it gave the same verdict on the second run (your noise floor)
- how many verdicts change if you swap one judge for another
- agreement by category, and each answering model's win rate under each judge

`--pin` writes `judges.lock.json`: each local judge's Ollama digest (an ID for the exact model) and the agreement it earned. It records any score, so read the results before you use the judge. It won't pin a model that changed during a run or was missing more than 5% of its verdicts in any run, and it can't be used with `--limit`. Each saved run records the model, digest, pairs, prompt, temperature and seed (but not Ollama's context length). If any of those differ, `check_judge.py` won't reuse the run, so use a new `--out` folder. The repo includes the lock file from the runs below. If your digest differs, `quickstart.py` stops, and so does `check_judge.py` unless you pass `--pin` to check and pin the model you have. The lock catches a change but can't bring the old model back, so keep a copy of the model files. The kit looks for the lock file in the folder you run it from. If the file or a local model's entry is missing, `pinned()` stops, and `check_judge.py` prints a note and runs. The check happens once, before your evals start. Hosted models aren't checked. `uv run python -m judgekit.pin verify` exits 1 if any pinned model changed or nothing is pinned (run it on the machine running Ollama).

Add a hosted reference judge with `--judge anthropic/claude-opus-5-5` (needs `ANTHROPIC_API_KEY` in `.env`) or any [LiteLLM model name](https://docs.litellm.ai/docs/providers), such as `openai/gpt-5-nano`.

**Where your data goes:** the pairs, labels and judge results are saved in your Opik workspace. A hosted judge's provider also gets the questions and answers. Opik's SDK sends usage analytics and error reports by default, and LiteLLM downloads its price list from GitHub.

<!-- results:start -->
## Results on the 160 MT-Bench pairs

Each judge ran twice. Claude Opus 5.5's runs and the first `gpt-oss:20b` run are from Nov 23, 2026. The second `gpt-oss:20b` run and both `gemma3:4b` runs are from Nov 30. Opik recorded the same digest for both `gpt-oss:20b` runs. In the lock file, each `date` is when the run behind its score was made. (`--pin` normally saves the date you pin the model.) These runs were made before the kit saved what each run tested, so it won't reuse their files.

The raw verdicts, reasons, token counts and timings for all six runs are in [`results/`](results/), one file per judge and run. They don't have the `tested` record that `check_judge.py` now saves with each run, so you can read them but can't resume from them. New runs go to the git-ignored `runs/` folder.

| Judge | Agrees with experts, run 1 | Run 2 | 95% interval, run 1 | Kappa, run 1 | Same verdict in both runs |
|---|---|---|---|---|---|
| Claude Opus 5.5 | 133/160 (83%) | 136/160 (85%) | 77-88% | 0.66 | 155/160 |
| `gpt-oss:20b` | 133/160 (83%) | 131/160 (82%) | 77-88% | 0.66 | 154/160 |
| `gemma3:4b` | 115/160 (72%) | 114/160 (71%) | 64-78% | 0.44 | 159/160 |

| Switch (run 1) | Verdicts that change | First judge matched the experts | Second judge matched | Neither did |
|---|---|---|---|---|
| Claude Opus 5.5 to `gpt-oss:20b` | 20/160 (12.5%) | 10 | 10 | 0 |
| Claude Opus 5.5 to `gemma3:4b` | 36/160 (22.5%) | 27 | 9 | 0 |
| `gpt-oss:20b` to `gemma3:4b` | 37/160 (23%) | 27 | 9 | 1 |

- **Missing verdicts count as misses for agreement and as their own category for kappa.** When runs or judges are compared, missing in both counts as the same verdict, and missing in only one counts as a change. Claude compared the answers on one pair in each run (a different pair each time) but gave no verdict, and so did `gemma3:4b` on the same pair in both runs. `gpt-oss:20b` refused one pair in both runs, and another pair timed out in run 2. Each switch above includes two pairs where one judge gave no verdict.
- **In run 2, switching from Claude to `gpt-oss:20b` changed 23 verdicts.** Claude matched the experts on 14 and `gpt-oss:20b` on 9.
- **The sample is small.** Run 1's intervals overlap for all three judges, but on the same pairs, `gemma3:4b` was clearly worse than either of the others (27 pairs to 9, p = 0.004, exact paired test). With 20 pairs per category, the category scores are too uncertain to rank judges. In writing, Claude matched the experts on 10 of 20 pairs and then 13, and `gpt-oss:20b` on 14 and then 12.
- **The experts don't always agree.** They agreed on 145 of 165 vote pairs (88%), across the 70 answer pairs with more than one vote left after ties were dropped. The other 90 labels come from one vote, including 15 of the 20 where Claude and `gpt-oss:20b` gave different results in run 1. Evenly split votes were left out, so two-vote pairs always agree. With three or more votes, it was 108 of 128 (84%).
- **Time and cost per run:** `gpt-oss:20b` took about 20 minutes and `gemma3:4b` about 4, on different days on a busy laptop. Claude took about 4 minutes and cost $2.37.
<!-- results:end -->

## Use the pinned judge in your own evals

Opik's built-in judges take a `model`:

```python
from opik.evaluation.metrics import Hallucination, AnswerRelevance
from opik.evaluation.suite_evaluators import LLMJudge
from judgekit.pin import pinned

JUDGE = pinned("ollama_chat/gpt-oss:20b")   # raises if it isn't pinned, or its digest has changed

hallucination = Hallucination(model=JUDGE)
relevance = AnswerRelevance(model=JUDGE)
suite_judge = LLMJudge(assertions=["The answer cites the refund policy"], model=JUDGE)
```

Run this from the repo. To use it in your own project, copy `judgekit/pin.py` (it only needs Python) and your `judges.lock.json`, then change the import.

Setting `OPIK_DEFAULT_LLM=ollama_chat/gpt-oss:20b` moves the metrics (`Hallucination`, `AnswerRelevance`, `GEval` and the rest) but not `LLMJudge`, the test-suite judge, which keeps its own `gpt-5-nano` default in 2.2.155. Pass `model=` to it.

The agreement check only covers judges that pick the better of two answers. It doesn't tell you how well a model works in `Hallucination` or other metrics, so check those against labels for that task.

The pairwise judge in this repo (`judgekit/pairwise.py`) is an Opik metric too, built on the same model layer, so it also takes any LiteLLM model name.

## Check your own labels

Put 100 to 200 examples your own reviewers labeled in a JSONL file with `id` (text, different for each pair), `question`, `answer_a`, `answer_b` and `human_winner` (`A` or `B`), then:

```bash
uv run check_judge.py --data my_labels.jsonl --judge ollama_chat/gpt-oss:20b --runs 2
```

MT-Bench answers come from 2023 models. A judge that agrees with experts there may not agree with your reviewers on your app, so this is the check that counts.

## After the switch: score production traffic with the same judge

Opik can run an LLM judge on production traces as an [online evaluation rule](https://www.comet.com/docs/opik/production/online-evaluation/rules?utm_source=github&utm_medium=referral&utm_campaign=pin-your-llm-judge&utm_content=readme). Add Ollama under Configuration > AI Providers ([docs](https://www.comet.com/docs/opik/administration/workspace-settings/ai_providers?utm_source=github&utm_medium=referral&utm_campaign=pin-your-llm-judge&utm_content=readme)) with a base URL ending in `/v1`, then pick that model in the rule. A self-hosted Opik running in Docker reaches Ollama on your machine at `http://host.docker.internal:11434/v1`; Opik Cloud needs a URL it can reach from the internet. Ollama doesn't ask for a login by default, so don't expose it directly.

`online_rule.py` does both steps:

```bash
uv run online_rule.py --project my-app --model gpt-oss:20b
```

The project must already exist. Each run of the script creates another rule, so run it once per project. On Nov 30, 2026, a rule it had created on a self-hosted Opik scored two new traces in about 20 seconds: 1 for a correct answer and 0 for a wrong one. That shows the rule runs, not how accurate it is. It wasn't tested on Opik Cloud.

- **The rule uses its own true/false prompt.** The agreement results above don't apply to it, so check it on your own labels.
- **The rule doesn't check the digest.** Opik calls the model by its tag, so run `uv run python -m judgekit.pin verify` on the machine running Ollama, from a folder with your `judges.lock.json`.
- **Empty traces can score 0.** Two test traces saved with no input or output both scored 0, so check that traces have both before trusting the scores.

## Gotchas

- **Ollama's context window.** [The default depends on your graphics memory](https://docs.ollama.com/context-length) (4,096 tokens on this laptop), and it can be smaller than a long judge prompt plus a reasoning model's thinking. Start Ollama with `OLLAMA_CONTEXT_LENGTH=8192`, and check its log for `truncating input prompt` or `truncated = 1`.
- **Not every Ollama model takes structured output.** Opik's built-in metrics ask for JSON on every call. `gemma4:e4b` on Ollama 0.40.16 refused with `structured output is unavailable`. On Nov 30, `gpt-oss:20b` and `gemma3:4b` each worked in one small test of `Hallucination`, `AnswerRelevance` and `LLMJudge`. The pairwise judge here reads `[[A]]` or `[[B]]` from plain text, so it works either way.
- **Older Ollama can't pull current models.** Ollama 0.14.3 got `412: requires a newer version of Ollama` on both models here; 0.40.16 worked.
- **Ollama cloud models are refused.** They run on another computer, so the local digest can't show whether they've changed. The check looks for models Ollama marks as remote, cloud tags (`cloud`, or ending in `-cloud`) and an `ollama.com` address.
- **The Ollama address comes from `OLLAMA_API_BASE`, including in `.env`.** The scripts load only that file, or the one you pass to `check_judge.py --env-file`. In your own project, LiteLLM loads `.env` when it's first imported, so `pinned()` imports LiteLLM before it reads the address. Either way, it checks the same Ollama the judge uses.
- **Use `ollama_chat/`.** It sends the system and user messages to Ollama's chat endpoint; `ollama/` goes through `/api/generate`.
- **Temperature 0 and a seed only work on the local judges.** LiteLLM refuses `temperature=0` for `claude-opus-5-5` ("Only temperature=1 is supported"), so the kit sends temperature and seed only to Ollama.
- **Parallel calls.** Start Ollama with `OLLAMA_NUM_PARALLEL=4` and keep `--threads` at the same number.
- **Give a laptop judge time.** Opik's LiteLLM layer waits 60 seconds per call. In an early attempt, 6 of 160 `gpt-oss:20b` calls timed out, so the kit gives local judges 300 seconds. Opik tries a failed call up to three times, so one pair can take about 15 minutes.
- **One judge at a time.** A `gemma3:4b` call sent while `gpt-oss:20b` was busy just waited: Ollama held it until `gpt-oss:20b` could be unloaded, and the call timed out. `check_judge.py` runs judges one after another.
- **Crashes mid-run.** `check_judge.py` saves each finished run under `raw/` and prints its output folder at the start. To continue, repeat the command with `--out` and that folder, such as `--out runs/<time>`. If every call in a run fails, that run isn't saved. If only some fail, they count as misses, and continuing won't retry them.
- **Don't start two first runs at once.** On a new Opik dataset, both can add the same pairs, and the script then refuses that dataset. Use a different `--dataset-name` for each data file too (in `quickstart.py`, change the name in the script).

## Files

| File | What it is |
|---|---|
| `quickstart.py` | One local judge, 20 pairs, one Opik experiment |
| `check_judge.py` | Any number of judges, the agreement report, `--pin` |
| `online_rule.py` | Adds an Opik rule that scores new traces with a local model |
| `judges.lock.json` | The digests and results for the two local judges tested here |
| `judgekit/pairwise.py` | The pairwise judge, an Opik metric (MT-Bench's general judge prompt, with no tie option; unlike MT-Bench, it gives no reference answers for math, reasoning or coding) |
| `judgekit/pin.py` | Ollama digests and `judges.lock.json` |
| `judgekit/settings.py` | Loads one settings file, and keeps a blank Opik key from being replaced by a saved one |
| `judgekit/agreement.py` | Agreement, kappa, intervals, flips, win rates |
| `data/` | 160 human-labeled pairs from MT-Bench (CC-BY-4.0) and how they were picked |
| `tests/` | Offline tests: `uv run pytest` |

Tested with Opik 2.2.155 (SDK and self-hosted server), LiteLLM 1.105.7, Ollama 0.40.16 and Python 3.12 on an M2 Max with 32 GB, Nov 23 and 30, 2026.

Questions or a wrong date: [open an issue](https://github.com/comet-ml/pin-your-llm-judge/issues).

## License

Code: Apache 2.0. Data: CC-BY-4.0, from [lmsys/mt_bench_human_judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) (Zheng et al., 2023); see `data/README.md`. The judge prompt is adapted from [FastChat](https://github.com/lm-sys/FastChat) (Apache 2.0).
