"""Alias for research/nls/mech/ledger.py (I13 Any-Side Ledger), for the harness: config {"mech": "ledger_i13"}.

The harness imports a mechanism by name, and base.py puts research/ at the front of the import path, so the name
"ledger" finds the older research/ledger.py (the v1 count book) instead of this folder's ledger.py. This file loads
ledger.py by its path under a name nothing else uses.
"""
import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("nls_mech_ledger", Path(__file__).with_name("ledger.py"))
_m = sys.modules.get("nls_mech_ledger")
if _m is None:
    _m = importlib.util.module_from_spec(_spec)
    sys.modules["nls_mech_ledger"] = _m
    _spec.loader.exec_module(_m)
Model, Words = _m.Model, _m.Words
