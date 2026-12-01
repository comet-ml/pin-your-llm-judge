"""Pin a local judge to the exact Ollama weights that passed your human check.

Ollama tags like `gpt-oss:20b` can be re-pushed. The digest identifies the exact
model behind a tag, so `judges.lock.json` records it next to the agreement the
judge earned, and `verify()` refuses to run a judge whose local digest differs.

    uv run python -m judgekit.pin verify             # exit 1 if any local judge drifted, or nothing is pinned
    uv run python -m judgekit.pin show               # what's pinned
"""

import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

LOCK_PATH = Path(os.environ.get("JUDGE_LOCK", "judges.lock.json"))
OLLAMA_PREFIXES = ("ollama/", "ollama_chat/")


class JudgeDriftError(RuntimeError):
    pass


def is_ollama(model: str) -> bool:
    return model.startswith(OLLAMA_PREFIXES)


def ollama_tag(model: str) -> str:
    tag = model.split("/", 1)[1]
    return tag if ":" in tag else tag + ":latest"


def ollama_base() -> str:
    """The Ollama address the judge will use. LiteLLM loads .env when it's first imported, so import it before reading this."""
    try:
        import litellm  # noqa: F401
    except ImportError:
        pass
    return (os.environ.get("OLLAMA_API_BASE") or "http://localhost:11434").rstrip("/")


def ollama_models(base: Optional[str] = None) -> dict[str, dict[str, Any]]:
    """Every model the local Ollama has, keyed by tag."""
    with urllib.request.urlopen(f"{base or ollama_base()}/api/tags", timeout=10) as resp:
        data = json.load(resp)
    return {m["name"]: m for m in data.get("models", [])}


def _runs_in_the_cloud(tag: str) -> bool:
    """True for Ollama's cloud model names (such as x:cloud and x:8b-cloud), and when the address is ollama.com itself."""
    version = tag.rsplit(":", 1)[-1]
    host = urlsplit(ollama_base()).hostname or ""
    return version == "cloud" or version.endswith("-cloud") or host == "ollama.com" or host.endswith(".ollama.com")


def local_info(model: str, models: Optional[dict[str, dict[str, Any]]] = None) -> dict[str, Any]:
    """Digest, size and quantization of a local Ollama model."""
    models = models if models is not None else ollama_models()
    tag = ollama_tag(model)
    m = models.get(tag, {})
    if _runs_in_the_cloud(tag) or m.get("remote_model") or m.get("remote_host"):
        raise JudgeDriftError(f"{tag} runs on another computer (an Ollama cloud model), so its local digest can't show whether it changed.")
    if tag not in models:
        raise JudgeDriftError(f"{tag} isn't in Ollama at {ollama_base()}. Run: ollama pull {tag}")
    details = m.get("details") or {}
    return {
        "digest": m["digest"],
        "parameter_size": details.get("parameter_size"),
        "quantization": details.get("quantization_level"),
    }


def load_lock(path: Path = LOCK_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"judges": {}}
    return json.loads(path.read_text())


def save_lock(lock: dict[str, Any], path: Path = LOCK_PATH) -> None:
    path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")


def find_entry(lock: dict[str, Any], model: str) -> Optional[dict[str, Any]]:
    """The lock entry for a local model. `ollama/x` and `ollama_chat/x` are the same model."""
    tag = ollama_tag(model)
    for name, entry in lock["judges"].items():
        if is_ollama(name) and ollama_tag(name) == tag:
            return entry
    return None


def verify(model: str, lock: Optional[dict[str, Any]] = None, models: Optional[dict[str, dict[str, Any]]] = None,
           require_pin: bool = False) -> str:
    """Return the model name if it's safe to judge with; raise JudgeDriftError if not.

    Hosted models pass through (there's no digest to check; that's the point of
    pinning a local one). A local model with no lock entry passes with a note,
    unless `require_pin` is set.
    """
    if not is_ollama(model):
        return model
    lock = lock if lock is not None else load_lock()
    pinned = find_entry(lock, model)
    info = local_info(model, models)
    if pinned is None:
        if require_pin:
            raise JudgeDriftError(f"{model} isn't pinned in {LOCK_PATH.absolute()}. Run check_judge.py --judge {model} --pin on your "
                                  "labels, or run this from the folder with your lock file (or set JUDGE_LOCK).")
        print(f"note: {model} isn't pinned yet (digest {info['digest'][:12]}). check_judge.py --pin records it.", file=sys.stderr)
        return model
    if pinned["digest"] != info["digest"]:
        raise JudgeDriftError(
            f"{model} changed: pinned digest {pinned['digest'][:12]}, local digest {info['digest'][:12]}. "
            f"Run check_judge.py --judge {model} --pin on your labels to check the new weights and pin them."
        )
    return model


def pinned(model: str) -> str:
    """Use in your own evals: Hallucination(model=pinned("ollama_chat/gpt-oss:20b")).

    Stops if a local model isn't in the lock file, or its digest has changed. Hosted models aren't checked.
    """
    return verify(model, require_pin=True)


def record(model: str, checked: dict[str, Any], info: dict[str, Any], lock: dict[str, Any]) -> None:
    """Pin a local judge at the digest that was tested (`info`, read before its runs), with the results."""
    tag = ollama_tag(model)
    for name in [m for m in lock["judges"] if is_ollama(m) and ollama_tag(m) == tag]:
        del lock["judges"][name]
    lock["judges"][model] = {"checked": checked, **info}


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "verify"
    lock = load_lock()
    if not lock["judges"]:
        print(f"nothing pinned in {LOCK_PATH.absolute()}", file=sys.stderr)
        return 1
    if cmd == "show":
        print(json.dumps(lock, indent=2))
        return 0
    failed = False
    models = ollama_models() if any(is_ollama(m) for m in lock["judges"]) else {}
    for model, entry in sorted(lock["judges"].items()):
        if not is_ollama(model):
            print(f"skip  {model} (hosted: nothing to pin)")
            continue
        try:
            verify(model, lock, models)
            print(f"ok    {model} {entry['digest'][:12]}")
        except JudgeDriftError as e:
            failed = True
            print(f"DRIFT {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
