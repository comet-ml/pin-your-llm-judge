"""Keep the tests offline: LiteLLM otherwise tries to download its price list when it's imported."""

import os

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
