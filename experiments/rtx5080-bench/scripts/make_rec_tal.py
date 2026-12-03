"""Generate tal_rec.py from the sync study's prototype tal_var.py: fix FLAGS to the recommended 'rec' set and bound
the TRACE log (the prototype appends one label per matrix-product chunk forever, which would grow during training).
Only these two statements change; the script fails if either is not found exactly once.

usage: python make_rec_tal.py tal_var.py OUT_tal_rec.py
"""

import hashlib
import re
import sys

REC = dict(early=True, lazy_mem=True, rb_noitem=True, hoist2_rb=True, xfer2=True, no_unique=True)


def main(src, dst):
    text = open(src, encoding="utf-8").read()
    m = list(re.finditer(r"^FLAGS = dict\((.*?)\)\n", text, flags=re.M | re.S))
    assert len(m) == 1, f"FLAGS statement found {len(m)} times"
    keys = re.findall(r"(\w+)=(?:True|False)", m[0].group(1))
    assert set(REC) <= set(keys), f"unknown rec flags: {set(REC) - set(keys)}"
    flags = ", ".join(f"{k}={k in REC}" for k in keys)
    new = f"FLAGS = dict({flags})  # fixed to the sync study's 'rec' arm by make_rec_tal.py\n"
    text2 = text[: m[0].start()] + new + text[m[0].end():]
    t = "TRACE = []  # branch taken by each matrix-product chunk / call\n"
    assert text2.count(t) == 1, "TRACE statement not found exactly once"
    text2 = text2.replace(t, 'TRACE = __import__("collections").deque(maxlen=4096)  # bounded by make_rec_tal.py\n')
    open(dst, "w", encoding="utf-8").write(text2)
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()
    print(f"REC_TAL src_sha256={h(text)} out_sha256={h(text2)} flags_on={sorted(REC)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
