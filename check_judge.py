"""Check LLM judges against human labels before you trust (or switch) one.

    uv run check_judge.py                                    # the two local judges, 160 pairs
    uv run check_judge.py --judge ollama_chat/gpt-oss:20b --runs 2 --pin
    uv run check_judge.py --judge anthropic/claude-opus-5-5  # needs ANTHROPIC_API_KEY

Each judge's run is an Opik experiment on the same dataset, so you can open
them side by side. Writes runs/<time>/results.json and results.md. Each
finished run is saved under raw/ right away. The output folder is printed at the
start: after an interruption, repeat the command with --out and that folder.
"""

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

import opik

from judgekit import agreement as ag
from judgekit import pin
from judgekit.run import DifferentPairsError, data_fingerprint, load_rows, opik_dataset, run_judge, what_was_tested
from judgekit.settings import load_settings

DEFAULT_JUDGES = ["ollama_chat/gpt-oss:20b", "ollama_chat/gemma3:4b"]
PROJECT = "pin-your-llm-judge"
BUNDLED_DATA = "data/mt_bench_human_160.jsonl"
MAX_MISSING = 0.05  # --pin refuses a run with a bigger share of missing verdicts than this


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judge", action="append", help="LiteLLM model name; repeat for several (default: two local judges)")
    p.add_argument("--data", default=BUNDLED_DATA, help="JSONL with question, answer_a, answer_b, human_winner")
    p.add_argument("--dataset-name", help="Opik dataset name (default: from the file name); use a different one for each data file")
    p.add_argument("--limit", type=int, help="judge only N pairs, spread across the file")
    p.add_argument("--runs", type=int, default=1, help="run each judge N times; 2+ gives the rerun noise floor")
    p.add_argument("--threads", type=int, default=4, help="pairs judged at once (match OLLAMA_NUM_PARALLEL)")
    p.add_argument("--pin", action="store_true", help="record each local judge's digest and result in judges.lock.json")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--out", help="output folder (default runs/<time>)")
    args = p.parse_args()
    if args.pin and args.limit is not None:
        p.error("--pin needs every pair, so it can't be used with --limit")

    if args.runs < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        p.error("--runs, --threads and --limit must be at least 1")

    judges = list(dict.fromkeys(args.judge or DEFAULT_JUDGES))
    if args.pin and not any(map(pin.is_ollama, judges)):
        p.error("--pin only works with local Ollama judges, and none of these are")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # so text a Windows terminal can't show doesn't stop the run
    load_settings(args.env_file)

    try:
        rows = load_rows(args.data, args.limit)
    except (OSError, ValueError) as e:
        print(f"stopped: {args.data}: {e}", file=sys.stderr)
        return 2

    tested: dict[str, dict] = {}  # each local judge's digest, read once, before its first run
    for model in judges:
        try:
            if not (args.pin and pin.is_ollama(model)):  # --pin checks the weights you have now, so changed weights are fine
                pin.verify(model)
            if pin.is_ollama(model):
                tested[model] = pin.local_info(model)
        except pin.JudgeDriftError as e:
            print(f"stopped: {e}", file=sys.stderr)
            return 2
        except OSError as e:
            print(f"stopped: can't reach Ollama at {pin.ollama_base()} ({e}). Start it with: ollama serve", file=sys.stderr)
            return 2

    labels = {r["id"]: r["human_winner"] for r in rows}
    stamp = dt.datetime.now().strftime("%Y-%m-%d-%H%M%S")
    out = Path(args.out or f"runs/{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    dataset_name = args.dataset_name or f"{Path(args.data).stem.replace('_', '-')}" + (f"-{len(rows)}" if args.limit else "")
    if not args.dataset_name and Path(args.data) != Path(BUNDLED_DATA):
        dataset_name += f"-{data_fingerprint(rows)[:6]}"  # an edited file gets its own dataset, so old pairs aren't judged again

    client = opik.Opik(project_name=PROJECT)
    try:
        dataset = opik_dataset(client, dataset_name, rows)
    except ValueError as e:
        print(f"stopped: {e}", file=sys.stderr)
        return 2

    print(f"saving to {out} (if this stops early, repeat the command with --out {out})", flush=True)
    runs: dict[str, list[dict]] = {m: [] for m in judges}
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    for run in range(1, args.runs + 1):
        for model in judges:
            short = model.split("/", 1)[-1]
            saved = raw / f"{_file_name(model)}-run{run}.json"
            check = what_was_tested(model, rows, tested.get(model, {}).get("digest"))
            if saved.exists():  # finished in an earlier, interrupted call with the same --out
                earlier = json.loads(saved.read_text())
                differs = changed_since(earlier.get("tested"), check)
                if differs:
                    print(f"stopped: {saved} was made with a different {', '.join(differs)}. Use a new --out folder.", file=sys.stderr)
                    return 2
                runs[model].append(earlier)
                print(f"run {run}/{args.runs}: {model}: using {saved}")
                continue
            if pin.is_ollama(model) and _digest_now(model) != check["ollama_digest"]:
                print(f"stopped: {model} changed, or Ollama isn't running. Use a new --out folder if it changed.", file=sys.stderr)
                return 2
            print(f"run {run}/{args.runs}: {model} on {len(rows)} pairs ...", flush=True)
            try:
                result = run_judge(
                    model, dataset, rows,
                    experiment_name=f"{short}-run{run}-{stamp}",
                    project_name=PROJECT,
                    threads=args.threads,
                    config={"run": run, "data": args.data, "ollama_digest": check["ollama_digest"]},
                )
            except DifferentPairsError as e:
                print(f"stopped: {e}, so it wasn't saved. Something else may have changed the Opik dataset. "
                      "Use a new --dataset-name.", file=sys.stderr)
                return 2
            if pin.is_ollama(model) and _digest_now(model) != check["ollama_digest"]:
                print(f"stopped: {model} changed during the run, or Ollama stopped, so this run wasn't saved. "
                      "Use a new --out folder if it changed.", file=sys.stderr)
                return 2
            errors = result["errors"]
            if len(errors) == len(rows):
                print(f"stopped: every call to {model} failed, so this run wasn't saved. First error: "
                      f"{result['reasons'].get(errors[0])}", file=sys.stderr)
                return 2
            result["tested"] = check
            _save(saved, result)
            runs[model].append(result)
            a = ag.agreement(result["verdicts"], labels)
            failed = f", {len(errors)} failed calls (counted as misses; resuming won't retry them, so use a new --out)" if errors else ""
            print(f"  agrees with humans {a['agree']}/{a['n']} ({a['rate']:.0%}), {result.get('judge_seconds', result['seconds']):.0f}s judging, ${result['usage']['cost_usd']:.2f}{failed}")

    summary = summarize(rows, labels, runs)
    (out / "results.json").write_text(json.dumps({"date": stamp, "data": args.data, "dataset": dataset_name, "summary": summary,
                                                   "runs": runs, "opik_version": opik.__version__}, indent=2))
    md = render(summary, stamp, len(rows))
    (out / "results.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"In Opik, open the project '{PROJECT}' > Experiments, select the runs on '{dataset_name}' and click Compare.\n"
          "If they aren't there, look in the project where that dataset was first created (often Default Project).")
    print(f"wrote {out}/results.json and results.md")

    if args.pin:
        lock = pin.load_lock()
        refused = []
        for model, info in tested.items():
            missing = max(sum(r["verdicts"].get(i) is None for i in labels) for r in runs[model])
            if missing > MAX_MISSING * len(rows):
                refused.append(f"{model} ({missing} of {len(rows)} verdicts missing in one run)")
                continue
            a = summary["judges"][model]["vs_humans"]
            pin.record(model, {"data": args.data, "n": a["n"], "agreement": round(a["rate"], 3), "kappa": round(a["kappa"], 3),
                               "date": dt.date.today().isoformat()}, info, lock)
            print(f"pinned {model} in {pin.LOCK_PATH}")
        pin.save_lock(lock)
        if refused:
            print(f"not pinned: {'; '.join(refused)}. Fix the cause, then run it again with a new --out folder.", file=sys.stderr)
            return 1
    return 0


def _save(path: Path, result: dict) -> None:
    """Write to a temporary file first, so a crash can't leave half a run that looks finished."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2))
    os.replace(temporary, path)


def _digest_now(model: str) -> str | None:
    try:
        return pin.local_info(model)["digest"]
    except (OSError, pin.JudgeDriftError):
        return None  # can't confirm it's the same model, so don't save the run


def _file_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model)


def changed_since(earlier: dict | None, now: dict) -> list[str]:
    """What's different between a saved run and this one. A saved run with no record counts as different."""
    if not earlier:
        return ["setup (it has no record of what was tested)"]
    return [k for k in now if earlier.get(k) != now[k]]


def summarize(rows: list[dict], labels: dict[str, str], runs: dict[str, list[dict]]) -> dict:
    has_cats = any(r.get("category") for r in rows)  # your own labels may not have categories
    cats = {r["id"]: r.get("category") or "none" for r in rows} if has_cats else {}
    gpt4 = {r["id"]: (_side(r, r.get("gpt4_2023_verdict"))) for r in rows if "gpt4_2023_verdict" in r}
    out: dict = {"experts": ag.expert_agreement(rows), "judges": {}, "switch": {}, "win_rates": {"humans": ag.win_rates(rows, labels)}}
    if gpt4:
        out["gpt4_2023"] = ag.agreement(gpt4, labels)
        out["gpt4_2023"]["consistent_only"] = ag.agreement({i: v for i, v in gpt4.items() if v}, labels)
        # No win-rate column for these: 27 of the 160 are ties or changed when the answers were swapped, and a
        # missing verdict counts as a loss for both answers, so it would make every model look worse.
    for model, results in runs.items():
        first = results[0]["verdicts"]
        j = {
            "vs_humans": ag.agreement(first, labels),
            "by_category": ag.by_group(first, labels, cats),
            "seconds": [r.get("judge_seconds", r["seconds"]) for r in results],
            "usage": [r["usage"] for r in results],
        }
        if len(results) > 1:
            j["rerun_changed"] = ag.flips(first, results[1]["verdicts"])
            j["vs_humans_run2"] = ag.agreement(results[1]["verdicts"], labels)
        out["judges"][model] = j
        out["win_rates"][model] = ag.win_rates(rows, first)
    models = list(runs)
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            out["switch"][f"{a} -> {b}"] = ag.flips(runs[a][0]["verdicts"], runs[b][0]["verdicts"])
    return out


def _side(row: dict, winner_model):
    if winner_model and winner_model == row.get("model_a"):
        return "A"
    if winner_model and winner_model == row.get("model_b"):
        return "B"
    return None  # tie, or GPT-4 changed its verdict when the order was swapped


def render(s: dict, stamp: str, n: int) -> str:
    lines = [f"# Judge check, {stamp}", "", f"{n} answer pairs with a human-picked winner (no ties).", "",
             "| Judge | Agrees with experts | 95% interval | Kappa | Picks answer A | Same verdict on rerun | Time (run 1) | Cost (all runs) |",
             "|---|---|---|---|---|---|---|---|"]
    e = s["experts"]
    if e["vote_pairs"]:
        lines.append(f"| Expert vs expert ({e['vote_pairs']} vote pairs on {e['items']} items) | {e['rate']:.0%} | | | | | | |")
    if "gpt4_2023" in s:
        g, c = s["gpt4_2023"], s["gpt4_2023"]["consistent_only"]
        lines.append(f"| GPT-4, 2023 verdicts from the dataset | {g['rate']:.0%} ({c['rate']:.0%} of the {c['n']} it judged consistently) | "
                     f"{g['ci95'][0]:.0%}-{g['ci95'][1]:.0%} | {g['kappa']:.2f} | {g['picked_a']:.0%} | | | |")
    for model, j in s["judges"].items():
        a = j["vs_humans"]
        rerun = f"{1 - j['rerun_changed']['rate']:.0%}" if "rerun_changed" in j else ""
        cost = sum(u["cost_usd"] for u in j["usage"])
        lines.append(f"| `{model}` | {a['agree']}/{a['n']} ({a['rate']:.0%}) | {a['ci95'][0]:.0%}-{a['ci95'][1]:.0%} | {a['kappa']:.2f} | "
                     f"{a['picked_a']:.0%} | {rerun} | {j['seconds'][0]:.0f}s | ${cost:.2f} |")
        if a["no_verdict"]:
            lines.append(f"|  ({a['no_verdict']} replies had no verdict and count as misses) | | | | | | | |")
    if s["switch"]:
        lines += ["", "## If you switch judges", "", "| From -> to | Verdicts that change |", "|---|---|"]
        for k, f in s["switch"].items():
            lines.append(f"| {k} | {f['changed']}/{f['n']} ({f['rate']:.0%}) |")
    cats = sorted({c for j in s["judges"].values() for c in j["by_category"]})
    if cats:
        lines += ["", "## Agreement by category", "", "| Judge | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
        for model, j in s["judges"].items():
            lines.append(f"| `{model}` | " + " | ".join(f"{j['by_category'][c]['rate']:.0%}" for c in cats) + " |")
    sources = list(s["win_rates"])
    answerers = sorted(s["win_rates"]["humans"])
    if not answerers:
        return "\n".join(lines) + "\n"
    lines += ["", "## Win rate of each answering model, by judge", ""]
    lines += ["| Model | " + " | ".join(sources) + " |", "|---|" + "---|" * len(sources)]
    for m in answerers:
        lines.append(f"| {m} | " + " | ".join(f"{s['win_rates'][src][m]['rate']:.0%}" for src in sources) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
