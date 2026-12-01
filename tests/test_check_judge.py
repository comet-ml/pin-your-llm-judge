"""check_judge.py from start to finish, with a fake judge, a fake Ollama and no Opik."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import check_judge
import online_rule
from judgekit import pin
from judgekit import pairwise
from judgekit import run as run_module
from judgekit.run import DifferentPairsError, data_fingerprint, load_rows, opik_dataset, run_judge, what_was_tested

REPO = Path(__file__).parent.parent
GEMMA = "ollama_chat/gemma3:4b"
ROWS = [{"id": str(i), "question": "q", "answer_a": "a", "answer_b": "b", "human_winner": "AB"[i % 2]} for i in range(40)]


class Fakes:
    def __init__(self):
        self.digest = "digest-1"
        self.after_run = None  # what the digest becomes while a run is going
        self.missing = [0]  # missing verdicts in each run (the last number repeats)
        self.calls = []

    def models(self, base=None):
        return {"gemma3:4b": {"name": "gemma3:4b", "digest": self.digest, "details": {}}}

    def run_judge(self, model, dataset, rows, **kwargs):
        self.calls.append(model)
        if self.after_run:
            self.digest = self.after_run
        ids = [r["id"] for r in rows]
        missing = ids[: self.missing[min(len(self.calls), len(self.missing)) - 1]]
        verdicts = {r["id"]: r["human_winner"] for r in rows} | {i: None for i in missing}
        return {"verdicts": verdicts, "reasons": {}, "errors": [], "seconds": 1.0, "judge_seconds": 1.0,
                "usage": {"calls": len(ids), "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}}


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    f = Fakes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pin, "ollama_models", f.models)
    monkeypatch.setattr(check_judge, "run_judge", f.run_judge)
    monkeypatch.setattr(check_judge, "opik_dataset", lambda client, name, rows: name)
    monkeypatch.setattr(check_judge.opik, "Opik", lambda **kwargs: None)
    write(ROWS)
    return f


def write(rows):
    with open("labels.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def check(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["check_judge.py", "--data", "labels.jsonl", "--env-file", "none", "--out", "out", *args])
    return check_judge.main()


def lock():
    return pin.load_lock()["judges"]


def test_own_labels_need_only_the_five_fields(fakes, monkeypatch, tmp_path):
    assert check(monkeypatch, "--judge", GEMMA, "--runs", "2", "--pin") == 0
    assert lock()[GEMMA]["digest"] == "digest-1" and lock()[GEMMA]["checked"]["n"] == 40
    report = (tmp_path / "out" / "results.md").read_text()
    assert "Expert vs expert" not in report and "Win rate" not in report and "by category" not in report


def test_a_model_name_without_a_provider_works(fakes, monkeypatch):
    assert check(monkeypatch, "--judge", "gpt-5-nano") == 0


def test_pin_refuses_limit(fakes, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        check(monkeypatch, "--judge", GEMMA, "--limit", "5", "--pin")
    assert "can't be used with --limit" in capsys.readouterr().err
    assert fakes.calls == []


def test_a_saved_run_is_reused_only_for_what_it_tested(fakes, monkeypatch):
    assert check(monkeypatch, "--judge", GEMMA) == 0
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 0
    assert len(fakes.calls) == 1 and lock()[GEMMA]["digest"] == "digest-1"

    fakes.digest = "digest-2"
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 2
    assert len(fakes.calls) == 1 and lock()[GEMMA]["digest"] == "digest-1"


@pytest.mark.parametrize("change", ["limit", "data", "no record"])
def test_a_saved_run_is_refused_if_the_pairs_changed_or_it_has_no_record(fakes, monkeypatch, tmp_path, change):
    first = ["--judge", GEMMA] + (["--limit", "20"] if change == "limit" else [])
    assert check(monkeypatch, *first) == 0
    if change == "data":
        write([{**ROWS[0], "answer_a": "edited"}, *ROWS[1:]])
    if change == "no record":
        saved = next((tmp_path / "out" / "raw").glob("*.json"))
        saved.write_text(json.dumps({k: v for k, v in json.loads(saved.read_text()).items() if k != "tested"}))
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 2
    assert lock() == {}


def test_a_model_that_changes_during_a_run_is_not_saved_or_pinned(fakes, monkeypatch, tmp_path):
    fakes.after_run = "digest-2"
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 2
    assert lock() == {} and not list((tmp_path / "out" / "raw").glob("*.json"))


def test_a_model_that_changed_can_be_checked_and_pinned(fakes, monkeypatch):
    pin.save_lock({"judges": {GEMMA: {"digest": "digest-0"}}})
    assert check(monkeypatch, "--judge", GEMMA) == 2
    assert fakes.calls == []
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 0
    assert lock()[GEMMA]["digest"] == "digest-1"


@pytest.mark.parametrize("missing, code", [([2, 2], 0), ([3, 0], 1), ([0, 3], 1), ([40, 40], 1)])
def test_pin_refuses_too_many_missing_verdicts_in_any_run(fakes, monkeypatch, missing, code):
    fakes.missing = missing
    assert check(monkeypatch, "--judge", GEMMA, "--runs", "2", "--pin") == code
    assert (GEMMA in lock()) == (code == 0)


def test_the_two_ollama_prefixes_get_their_own_files_and_one_pin(fakes, monkeypatch):
    assert check(monkeypatch, "--judge", "ollama/gemma3:4b", "--judge", GEMMA, "--pin") == 0
    assert len(fakes.calls) == 2
    assert list(lock()) == [GEMMA]


def test_pinned_stops_on_a_changed_or_unpinned_model(fakes):
    with pytest.raises(pin.JudgeDriftError, match="isn't pinned"):
        pin.pinned(GEMMA)
    pin.save_lock({"judges": {GEMMA: {"digest": "digest-0"}}})
    for name in (GEMMA, "ollama/gemma3:4b"):
        with pytest.raises(pin.JudgeDriftError, match="pinned digest digest-0"):
            pin.pinned(name)
    assert pin.pinned("anthropic/claude-opus-5-5") == "anthropic/claude-opus-5-5"


def test_verify_command_fails_when_nothing_is_pinned(fakes):
    assert pin.main(["verify"]) == 1


@pytest.mark.parametrize("bad, message", [
    ({"human_winner": "a"}, "human_winner must be A or B"),
    ({"id": "1"}, "used more than once"),
    ({"question": None}, "missing question"),
    ({"id": 0}, "id must be text"),
    ({"answer_a": 5}, "answer_a must be text"),
])
def test_bad_labels_stop_before_any_judge_runs(fakes, monkeypatch, capsys, bad, message):
    row = {k: v for k, v in {**ROWS[0], **bad}.items() if v is not None}
    write([row, *ROWS[1:]])
    assert check(monkeypatch, "--judge", GEMMA) == 2
    assert message in capsys.readouterr().err and fakes.calls == []


def test_limit_covers_the_whole_file(fakes):
    write([{**ROWS[0], "id": str(i)} for i in range(160)])
    rows = load_rows("labels.jsonl", limit=100)
    assert len({r["id"] for r in rows}) == 100 and int(rows[-1]["id"]) > 155


def test_repeating_a_judge_runs_it_once(fakes, monkeypatch, tmp_path):
    assert check(monkeypatch, "--judge", GEMMA, "--judge", GEMMA) == 0
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert fakes.calls == [GEMMA] and len(results["runs"][GEMMA]) == 1  # not counted as a rerun that changed nothing


def test_a_model_that_changes_between_judges_stops_before_the_next_run(fakes, monkeypatch):
    fakes.after_run = "digest-2"
    assert check(monkeypatch, "--judge", "openai/fake", "--judge", GEMMA) == 2
    assert fakes.calls == ["openai/fake"]


def test_an_edited_file_gets_its_own_dataset(fakes, monkeypatch):
    names = []
    monkeypatch.setattr(check_judge, "opik_dataset", lambda client, name, rows: names.append(name))
    check(monkeypatch, "--judge", "openai/fake")
    write([{**ROWS[0], "answer_a": "edited"}, *ROWS[1:]])
    check(monkeypatch, "--judge", "openai/fake", "--out", "out2")
    assert len(set(names)) == 2


class FakeDataset:
    def __init__(self, items=()):
        self.items = list(items)

    def insert(self, items):
        self.items += [i for i in items if i not in self.items]  # like Opik, skip items it already has

    def get_items(self):
        return self.items


def client_with(items=()):
    dataset = FakeDataset(items)
    return SimpleNamespace(dataset=dataset, get_or_create_dataset=lambda name, description: dataset)


@pytest.mark.parametrize("edited", [{"question": "x"}, {"answer_a": "x"}, {"answer_b": "x"}, {"human_winner": "B"}, {"id": "x"}])
def test_a_dataset_with_other_pairs_is_refused_and_left_alone(edited):
    client = client_with()
    assert opik_dataset(client, "d", ROWS) is client.dataset
    with pytest.raises(DifferentPairsError, match="doesn't match your pairs"):
        opik_dataset(client, "d", [{**ROWS[0], **edited}, *ROWS[1:]])
    assert len(client.dataset.items) == len(ROWS)
    assert opik_dataset(client, "d", ROWS) is client.dataset  # the original pairs still work


def test_a_partly_filled_dataset_is_finished_and_repeats_are_refused():
    client = client_with()
    opik_dataset(client, "d", ROWS[:10])
    opik_dataset(client, "d", ROWS)
    assert len(client.dataset.items) == len(ROWS)
    client.dataset.items.append({**client.dataset.items[0], "note": "the same pair again"})
    with pytest.raises(DifferentPairsError):
        opik_dataset(client, "d", ROWS)

    first = as_items(ROWS[:1])[0]
    client = client_with([first, {**first, "note": "the same pair again"}])
    with pytest.raises(DifferentPairsError):
        opik_dataset(client, "d", ROWS)
    assert len(client.dataset.items) == 2  # nothing was added


def test_a_refused_dataset_stops_before_any_judge_runs(fakes, monkeypatch):
    def refuse(client, name, rows):
        raise DifferentPairsError("doesn't match")
    monkeypatch.setattr(check_judge, "opik_dataset", refuse)
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 2
    assert fakes.calls == [] and lock() == {}


class FakeJudge:
    made_with = {}

    def __init__(self, **kwargs):
        FakeJudge.made_with = kwargs
        self.usage = {"calls": 0}

    def score(self, question, answer_a, answer_b):
        if question == "fail":
            raise RuntimeError("no reply")
        return SimpleNamespace(metadata={"verdict": "A"}, reason="because")


def real_run(monkeypatch, rows, items):
    """The real run_judge(), with a fake judge, and an evaluate() that gives it `items`."""
    monkeypatch.setattr(run_module, "PairwiseJudge", FakeJudge)
    monkeypatch.setattr(run_module, "evaluate", lambda task, **kwargs: [task(item) for item in items])
    return run_judge(GEMMA, None, rows, "experiment", "project")


def as_items(rows):
    return [{**r, "id": "opik-" + r["id"], "pair_id": r["id"]} for r in rows]


def test_a_failed_call_is_a_missing_verdict(monkeypatch):
    rows = [{**ROWS[0], "question": "fail"}, ROWS[1]]
    result = real_run(monkeypatch, rows, as_items(rows))
    assert result["verdicts"] == {"0": None, "1": "A"} and result["errors"] == ["0"]


@pytest.mark.parametrize("change", ["extra", "edited copy", "missing"])
def test_a_run_that_judged_other_pairs_is_refused(monkeypatch, change):
    items = as_items(ROWS)
    if change == "extra":
        items.append({**items[0], "pair_id": "new"})
    if change == "edited copy":  # the same id, so it would replace the real verdict
        items.append({**items[0], "answer_a": "edited"})
    if change == "missing":
        items.pop()
    with pytest.raises(DifferentPairsError):
        real_run(monkeypatch, ROWS, items)


def test_a_run_that_judged_other_pairs_is_not_saved_or_pinned(fakes, monkeypatch, tmp_path):
    def other_pairs(*args, **kwargs):
        raise DifferentPairsError("the pairs judged weren't yours")
    monkeypatch.setattr(check_judge, "run_judge", other_pairs)
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 2
    assert lock() == {} and not list((tmp_path / "out" / "raw").glob("*.json"))


def test_ollama_stopping_during_a_run_is_not_saved_or_pinned(fakes, monkeypatch, tmp_path):
    def stopped(base=None):
        if fakes.calls:
            raise OSError("connection refused")
        return Fakes.models(fakes)
    monkeypatch.setattr(pin, "ollama_models", stopped)
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 2
    assert lock() == {} and not list((tmp_path / "out" / "raw").glob("*.json"))


def test_pin_saves_the_digest_that_was_tested_not_a_later_one(fakes, monkeypatch):
    summarize = check_judge.summarize

    def change_then_summarize(*args):
        fakes.digest = "digest-2"
        return summarize(*args)
    monkeypatch.setattr(check_judge, "summarize", change_then_summarize)
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 0
    assert lock()[GEMMA]["digest"] == "digest-1"


def test_verify_command_fails_after_a_model_changes(fakes):
    pin.save_lock({"judges": {GEMMA: {"digest": "digest-1"}}})
    assert pin.main(["verify"]) == 0
    fakes.digest = "digest-2"
    assert pin.main(["verify"]) == 1


@pytest.mark.parametrize("field", ["remote_model", "remote_host"])
def test_an_ollama_cloud_model_is_refused(fakes, monkeypatch, field):
    cloud = {"gemma3:4b": {"digest": "digest-1", field: "somewhere"}}
    monkeypatch.setattr(pin, "ollama_models", lambda base=None: cloud)
    assert check(monkeypatch, "--judge", GEMMA, "--pin") == 2
    assert fakes.calls == [] and lock() == {}
    pin.save_lock({"judges": {GEMMA: {"digest": "digest-1"}}})
    with pytest.raises(pin.JudgeDriftError, match="another computer"):
        pin.pinned(GEMMA)


def run_with_fake_litellm(tmp_path, litellm_code, code, **env):
    """Run `code` in a new Python where `import litellm` runs `litellm_code`, as if it had loaded .env."""
    (tmp_path / "litellm.py").write_text("import os\n" + litellm_code)
    keep = {k: v for k, v in os.environ.items() if k not in ("OLLAMA_API_BASE", "LITELLM_MODE") and not k.startswith("OPIK_")}
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True,
                            env={**keep, "PYTHONPATH": str(tmp_path), **env})
    return result.stdout.strip()


def test_the_digest_check_uses_the_ollama_address_litellm_loads(tmp_path):
    out = run_with_fake_litellm(tmp_path, "os.environ.setdefault('OLLAMA_API_BASE', 'http://from-env-file:1/')",
                                "from judgekit import pin; print(pin.ollama_base())")
    assert out == "http://from-env-file:1"


def test_pin_works_without_litellm(tmp_path):
    out = run_with_fake_litellm(tmp_path, "raise ImportError", "from judgekit import pin; print(pin.ollama_base())")
    assert out == "http://localhost:11434"


def test_litellm_cannot_bring_back_a_blank_opik_setting(tmp_path):
    (tmp_path / "settings.env").write_text("OPIK_API_KEY=\n")
    code = ("import os; from judgekit.settings import load_settings; load_settings(os.environ['ENV_FILE']); import litellm; "
            "print([n for n in ('OPIK_API_KEY', 'OPIK_WORKSPACE') if n in os.environ])")
    out = run_with_fake_litellm(tmp_path, "[os.environ.setdefault(n, '') for n in ('OPIK_API_KEY', 'OPIK_WORKSPACE')]", code,
                                ENV_FILE=str(tmp_path / "settings.env"))
    assert out == "[]"


def test_quickstart_checks_settings_then_the_digest_before_using_opik(fakes, monkeypatch):
    steps = []
    monkeypatch.chdir(REPO)
    monkeypatch.setattr("judgekit.settings.load_settings", lambda: steps.append("settings"))
    monkeypatch.setattr(pin, "ollama_models", lambda base=None: steps.append("digest") or fakes.models())
    monkeypatch.setattr("opik.Opik", lambda **kwargs: steps.append("opik"))
    with pytest.raises(pin.JudgeDriftError, match="changed"):
        runpy.run_path("quickstart.py")
    assert steps == ["settings", "digest"]


def test_label_files_can_have_any_unicode_text(fakes, tmp_path):
    text = "caf\u00e9 \u201cquoted\u201d line\u2028separator next\u0085line"
    row = json.dumps({**ROWS[0], "answer_a": text}, ensure_ascii=False)
    for start in (b"", b"\xef\xbb\xbf"):  # some Windows apps add those three bytes
        (tmp_path / "labels.jsonl").write_bytes(start + row.encode("utf-8") + b"\r\n")
        assert load_rows("labels.jsonl")[0]["answer_a"] == text


def test_label_files_are_read_as_utf8_on_every_computer(fakes, monkeypatch):
    encodings = []
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, encoding=None, **kw: encodings.append(encoding) or read_text(self, encoding, **kw))
    load_rows("labels.jsonl")
    assert encodings == ["utf-8-sig"]


def test_a_null_answer_is_refused_and_an_empty_one_is_allowed(fakes):
    write([{**ROWS[0], "answer_a": ""}])
    assert load_rows("labels.jsonl")[0]["answer_a"] == ""
    for field in ("question", "answer_a", "answer_b"):
        write([{**ROWS[0], field: None}])
        with pytest.raises(ValueError, match=f"{field} must be text"):
            load_rows("labels.jsonl")


@pytest.mark.parametrize("option", ["--runs", "--limit", "--threads"])
@pytest.mark.parametrize("value", ["0", "-5"])
def test_counts_must_be_at_least_1(fakes, monkeypatch, option, value):
    with pytest.raises(SystemExit):
        check(monkeypatch, "--judge", GEMMA, option, value)
    assert fakes.calls == []


@pytest.mark.parametrize("url, code", [(None, 0), ("http://old:1/v1/", 0), ("http://new:1/v1", 2)])
def test_online_rule_stops_if_the_provider_uses_another_url(monkeypatch, url, code):
    rules = []
    provider = SimpleNamespace(provider="ollama", provider_name="ollama", base_url="http://old:1/v1",
                               configuration={"models": "custom-llm/ollama/gpt-oss:20b"})
    rest = SimpleNamespace(
        llm_provider_key=SimpleNamespace(find_llm_provider_keys=lambda: SimpleNamespace(content=[provider])),
        projects=SimpleNamespace(retrieve_project=lambda name: SimpleNamespace(id="project-1")),
        automation_rule_evaluators=SimpleNamespace(create_automation_rule_evaluator=lambda request: rules.append(request)))
    monkeypatch.setattr(online_rule, "load_settings", lambda: None)
    monkeypatch.setattr(online_rule.opik, "Opik", lambda: SimpleNamespace(rest_client=rest))
    monkeypatch.setattr("sys.argv", ["online_rule.py", "--project", "my-app"] + (["--ollama-url", url] if url else []))
    assert online_rule.main() == code
    assert len(rules) == (1 if code == 0 else 0)


def test_the_record_of_what_was_tested_changes_with_everything_it_covers(monkeypatch):
    base = what_was_tested(GEMMA, ROWS, "digest-1")
    others = [
        what_was_tested("ollama/gemma3:4b", ROWS, "digest-1"),
        what_was_tested(GEMMA, ROWS, "digest-2"),
        what_was_tested(GEMMA, ROWS[1:], "digest-1"),
        what_was_tested(GEMMA, ROWS, "digest-1", seed=1),
        what_was_tested(GEMMA, ROWS, "digest-1", temperature=1.0),
    ]
    monkeypatch.setattr(run_module, "SYSTEM_PROMPT", "a different prompt")
    others.append(what_was_tested(GEMMA, ROWS, "digest-1"))
    monkeypatch.undo()
    monkeypatch.setattr(run_module, "USER_TEMPLATE", "a different template")
    others.append(what_was_tested(GEMMA, ROWS, "digest-1"))
    assert all(check_judge.changed_since(base, o) for o in others)
    assert check_judge.changed_since(base, dict(base)) == []
    assert data_fingerprint(ROWS) != data_fingerprint([{**ROWS[0], "human_winner": "B"}, *ROWS[1:]])


def opik_settings(tmp_path, settings, dotenv="", saved="", **env):
    """What real Opik would use after load_settings("chosen.env"), with the real LiteLLM. Nothing is sent anywhere."""
    (tmp_path / "chosen.env").write_text(settings)
    (tmp_path / ".env").write_text(dotenv)
    (tmp_path / "saved.config").write_text("[opik]\n" + saved)
    keep = {k: v for k, v in os.environ.items() if k not in ("OLLAMA_API_BASE", "LITELLM_MODE") and not k.startswith("OPIK_")}
    code = ("from judgekit.settings import load_settings; load_settings('chosen.env'); import os, json; from opik.config import OpikConfig; "
            "c = OpikConfig(); print(json.dumps([c.url_override, c.api_key, c.workspace, os.environ.get('OLLAMA_API_BASE')]))")
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True,
                            env={**keep, "PYTHONPATH": str(REPO), "OPIK_CONFIG_PATH": str(tmp_path / "saved.config"), **env})
    return json.loads(result.stdout.strip().splitlines()[-1])


SAVED = "url_override = https://saved.example/api/\napi_key = saved-key\nworkspace = saved-team\n"


def test_only_the_chosen_settings_file_is_loaded(tmp_path):
    url, key, workspace, ollama = opik_settings(
        tmp_path, "OPIK_API_KEY=chosen-key\nOPIK_WORKSPACE=chosen-team\n",
        dotenv="OPIK_URL_OVERRIDE=http://other.example/api\nOLLAMA_API_BASE=http://other.example\n", LITELLM_MODE="DEV")
    assert (key, workspace, ollama) == ("chosen-key", "chosen-team", None)
    assert "other.example" not in url


def test_a_blank_key_does_not_send_the_saved_one_to_another_address(tmp_path):
    settings = "OPIK_URL_OVERRIDE=http://other.example/api\nOPIK_API_KEY=\nOPIK_WORKSPACE=\n"
    assert opik_settings(tmp_path, settings, saved=SAVED)[:3] == ["http://other.example/api", None, "default"]


def test_blank_settings_with_no_address_use_the_saved_login(tmp_path):
    settings = "OPIK_URL_OVERRIDE=\nOPIK_API_KEY=\nOPIK_WORKSPACE=\n"
    assert opik_settings(tmp_path, settings, saved=SAVED)[:3] == ["https://saved.example/api/", "saved-key", "saved-team"]


def test_check_judge_loads_the_file_you_choose(fakes, monkeypatch):
    loaded = []
    monkeypatch.setattr(check_judge, "load_settings", loaded.append)
    assert check(monkeypatch, "--judge", GEMMA, "--env-file", "staging.env") == 0
    assert loaded == ["staging.env"]


def test_each_answer_is_shown_under_its_own_letter(monkeypatch):
    sent = []

    def reply(messages):
        sent.extend(messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Why. [[B]]"))], usage=None)
    model = SimpleNamespace(model_name="fake", generate_provider_response=reply)
    monkeypatch.setattr(pairwise.models_factory, "get", lambda **kwargs: model)
    result = pairwise.PairwiseJudge(model="fake", track=False).score(question="Q1", answer_a="FIRST", answer_b="SECOND")
    assert result.metadata["verdict"] == "B"
    text = sent[1]["content"]
    assert "[The Start of Assistant A's Answer]\nFIRST\n[The End of Assistant A's Answer]" in text
    assert "[The Start of Assistant B's Answer]\nSECOND\n[The End of Assistant B's Answer]" in text


@pytest.mark.parametrize("verdict, label, score", [("A", "A", 1), ("B", "B", 1), ("A", "B", 0), ("B", "A", 0), (None, "A", 0)])
def test_the_opik_score_is_1_only_when_the_judge_matches_the_label(verdict, label, score):
    assert run_module.AgreesWithHuman().score(verdict=verdict, human_winner=label).value == score


@pytest.mark.parametrize("model, expected", [(GEMMA, (0.0, 42, 300)), ("anthropic/claude-opus-5-5", (None, None, None))])
def test_only_local_judges_get_a_temperature_seed_and_longer_timeout(monkeypatch, model, expected):
    monkeypatch.setattr(run_module, "PairwiseJudge", FakeJudge)
    monkeypatch.setattr(run_module, "evaluate", lambda task, **kwargs: [task(item) for item in as_items(ROWS)])
    run_judge(model, None, ROWS, "experiment", "project")
    assert tuple(FakeJudge.made_with[k] for k in ("temperature", "seed", "timeout")) == expected


@pytest.mark.parametrize("failed, code", [(40, 2), (39, 0)])
def test_a_run_where_every_call_failed_is_not_saved(fakes, monkeypatch, tmp_path, capsys, failed, code):
    def failing(model, dataset, rows, **kwargs):
        ids = [r["id"] for r in rows][:failed]
        result = fakes.run_judge(model, dataset, rows)
        return {**result, "errors": ids, "reasons": dict.fromkeys(ids, "no API key"), "verdicts": result["verdicts"] | dict.fromkeys(ids)}
    monkeypatch.setattr(check_judge, "run_judge", failing)
    assert check(monkeypatch, "--judge", "openai/fake") == code
    assert len(list((tmp_path / "out" / "raw").glob("*.json"))) == (0 if code else 1)
    printed = capsys.readouterr()
    assert "First error: no API key" in printed.err if code else "resuming won't retry them" in printed.out


def test_a_crash_while_saving_does_not_leave_a_finished_run(fakes, monkeypatch, tmp_path):
    def crash(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(check_judge.os, "replace", crash)
    with pytest.raises(KeyboardInterrupt):
        check(monkeypatch, "--judge", GEMMA)
    assert not list((tmp_path / "out" / "raw").glob("*.json"))


def test_the_output_folder_is_printed_before_the_first_run_and_works_with_out(fakes, monkeypatch, capsys):
    run, before = fakes.run_judge, []

    def stop_second_run(*args, **kwargs):
        before.append(capsys.readouterr().out)
        if len(before) == 2:
            raise KeyboardInterrupt
        return run(*args, **kwargs)
    monkeypatch.setattr(check_judge, "run_judge", stop_second_run)
    command = ["check_judge.py", "--data", "labels.jsonl", "--env-file", "none", "--judge", GEMMA, "--runs", "2"]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(KeyboardInterrupt):
        check_judge.main()
    folder = before[0].split("--out ")[1].split(")")[0]
    monkeypatch.setattr(check_judge, "run_judge", run)
    monkeypatch.setattr("sys.argv", [*command, "--out", folder])
    assert check_judge.main() == 0
    assert len(fakes.calls) == 2  # one before it stopped and one after


def test_pin_needs_a_local_judge(fakes, monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        check(monkeypatch, "--judge", "openai/fake", "--pin")
    assert fakes.calls == [] and not (tmp_path / "judges.lock.json").exists()


def test_limit_uses_its_own_dataset(fakes, monkeypatch):
    names = []
    monkeypatch.setattr(check_judge, "BUNDLED_DATA", "labels.jsonl")  # bundled data gets no fingerprint in its name
    monkeypatch.setattr(check_judge, "opik_dataset", lambda client, name, rows: names.append(name))
    check(monkeypatch, "--judge", GEMMA)
    check(monkeypatch, "--judge", GEMMA, "--limit", "5", "--out", "out2")
    assert names == ["labels", "labels-5"]


@pytest.mark.parametrize("tag, address", [
    ("gemma3:cloud", None), ("gemma3:4b-cloud", None), ("gemma3:4b", "https://ollama.com"), ("gemma3:4b", "https://api.ollama.com/")])
def test_cloud_names_and_addresses_are_refused_even_if_ollama_does_not_mark_them(monkeypatch, tag, address):
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    if address:
        monkeypatch.setenv("OLLAMA_API_BASE", address)
    with pytest.raises(pin.JudgeDriftError, match="another computer"):
        pin.local_info("ollama_chat/" + tag, {tag: {"digest": "digest-1"}})
    monkeypatch.setenv("OLLAMA_API_BASE", "http://notollama.com:11434")
    assert pin.local_info("ollama_chat/my-cloud-model:4b", {"my-cloud-model:4b": {"digest": "digest-1"}})["digest"] == "digest-1"


def fake_opik(monkeypatch, changes, providers=(), project_exists=True):
    def find_project(name):
        if not project_exists:
            raise LookupError(name)
        return SimpleNamespace(id="project-1")
    rest = SimpleNamespace(
        llm_provider_key=SimpleNamespace(find_llm_provider_keys=lambda: SimpleNamespace(content=list(providers)),
                                         store_llm_provider_api_key=lambda **kwargs: changes.append("provider")),
        projects=SimpleNamespace(retrieve_project=find_project),
        automation_rule_evaluators=SimpleNamespace(create_automation_rule_evaluator=lambda request: changes.append("rule")))
    monkeypatch.setattr(online_rule, "load_settings", lambda: changes.append("settings"))
    monkeypatch.setattr(online_rule.opik, "Opik", lambda: changes.append("opik") or SimpleNamespace(rest_client=rest))
    monkeypatch.setattr("sys.argv", ["online_rule.py", "--project", "my-app"])


def test_online_rule_changes_nothing_if_the_project_does_not_exist(monkeypatch):
    changes = []
    fake_opik(monkeypatch, changes, project_exists=False)
    with pytest.raises(LookupError):
        online_rule.main()
    assert changes == ["settings", "opik"]


def test_online_rule_loads_settings_first_then_adds_the_provider_and_rule(monkeypatch):
    changes = []
    fake_opik(monkeypatch, changes)
    assert online_rule.main() == 0
    assert changes == ["settings", "opik", "provider", "rule"]


def test_online_rule_stops_if_the_provider_does_not_have_the_model(monkeypatch):
    changes = []
    provider = SimpleNamespace(provider="ollama", provider_name="ollama", base_url="http://old:1/v1",
                               configuration={"models": "custom-llm/ollama/another-model"})
    fake_opik(monkeypatch, changes, providers=[provider])
    assert online_rule.main() == 2
    assert changes == ["settings", "opik"]
