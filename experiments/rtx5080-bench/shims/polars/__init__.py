"""Minimal stand-in for polars, used only when the python has no polars (run_all.sh adds shims/ to PYTHONPATH only
then). Ultralytics training needs polars only in BaseTrainer.read_results_csv (results.csv -> dict for the
checkpoint); this implements exactly that call: read_csv(bytes, ...).to_dict(as_series=False)."""

import csv
import io

__version__ = "0.0-shim"


def _num(s):
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


class DataFrame:
    def __init__(self, cols):
        self._cols = cols

    def to_dict(self, as_series=True):
        return {k: list(v) for k, v in self._cols.items()}


def read_csv(src, **kwargs):
    text = src.decode() if isinstance(src, (bytes, bytearray)) else open(src).read()
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return DataFrame({})
    hdr = [h.strip() for h in rows[0]]
    return DataFrame({h: [_num(r[i].strip()) for r in rows[1:] if len(r) > i] for i, h in enumerate(hdr)})
