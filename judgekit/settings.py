"""Load one settings file before anything reads a setting."""

import os
from pathlib import Path

from dotenv import load_dotenv


def load_settings(env_file: str | Path = ".env") -> None:
    """Load `env_file` and no other settings file, and never pair its Opik address with a saved Opik login it left blank."""
    load_dotenv(env_file)
    # LiteLLM loads .env when it's first imported, which could add an Opik address from a different file. This turns that off.
    os.environ["LITELLM_MODE"] = "PRODUCTION"
    import litellm  # noqa: F401  (now, so nothing it does on import can change a setting after we've read it)

    if os.environ.get("OPIK_URL_OVERRIDE"):
        # Keep a blank key: it means "no key". Without it, Opik would send the key `opik configure` saved to this address.
        if os.environ.get("OPIK_WORKSPACE") == "":
            os.environ["OPIK_WORKSPACE"] = "default"
    else:
        # No address, so use what `opik configure` saved. Blank values would hide it.
        for name in ("OPIK_API_KEY", "OPIK_WORKSPACE", "OPIK_URL_OVERRIDE"):
            if os.environ.get(name) == "":
                del os.environ[name]
