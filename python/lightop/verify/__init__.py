# SPDX-License-Identifier: Apache-2.0
"""Optional verify operators. No GPU work on import."""

from functools import cache
from importlib import import_module

VERIFY_ABI = 1


@cache
def prepare(name):
    """Compile one installed operator without launching it or modifying model state."""
    if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
        raise ValueError("Expected a verification operator name")
    return import_module(f".{name}", __name__).prepare()
