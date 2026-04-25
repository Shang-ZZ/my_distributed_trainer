"""
Safe import mechanism for TinyMSA_DDTree_MT.

Problem: TinyMSA's internal files use `from models.xxx import ...` which
conflicts with this framework's own `models` package.

Solution: temporarily stash our `models.*` entries from sys.modules,
load TinyMSA modules under the `models.*` namespace so their internal
imports resolve correctly, capture the class object (which holds permanent
references to its dependencies), then restore our framework's `models.*`.

This is done once at module-import time and cached.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from typing import Type

# Absolute path to the TinyMSA project root.
# Adjust this if you move the project.
TINYMSA_ROOT = r"D:\pythonProject\ResearchTraining\TinyMSA_DDTree_MT"

# Load order matters: each file must be loaded after its dependencies.
_MODULE_FILES = [
    ("models.attention",    os.path.join(TINYMSA_ROOT, "models", "attention.py")),
    ("models.encoder",      os.path.join(TINYMSA_ROOT, "models", "encoder.py")),
    ("models.fusion",       os.path.join(TINYMSA_ROOT, "models", "fusion.py")),
    ("models.fast_decoder", os.path.join(TINYMSA_ROOT, "models", "fast_decoder.py")),
    ("models.model",        os.path.join(TINYMSA_ROOT, "models", "model.py")),
]

_cache: dict = {}   # stores loaded classes after first call


def load_tinymsa_model_class():
    """Return TinyMSA's Model class, loading it exactly once."""
    if "Model" in _cache:
        return _cache["Model"]

    # ── 1. Stash framework's models.* entries ────────────────────────────────
    stashed = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == "models" or k.startswith("models.")
    }

    try:
        # ── 2. Load TinyMSA modules into models.* namespace ──────────────────
        for mod_name, path in _MODULE_FILES:
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"TinyMSA source not found: {path}\n"
                    f"Check TINYMSA_ROOT in models/tiny_msa/loader.py"
                )
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod  = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)

        # ── 3. Capture class (permanently bound to its module globals) ────────
        Model          = sys.modules["models.model"].Model
        _cache["Model"] = Model

    finally:
        # ── 4. Always remove TinyMSA's models.* regardless of errors ─────────
        for k in list(sys.modules):
            if k == "models" or k.startswith("models."):
                del sys.modules[k]

        # ── 5. Restore framework models.* ────────────────────────────────────
        sys.modules.update(stashed)

    return _cache["Model"]
