"""Replace home-directory paths with <HOME> in every text file under a directory (in place).
usage: python sanitize.py DIR"""

import sys
from pathlib import Path

from common import sanitize_text

n = 0
for p in Path(sys.argv[1]).rglob("*"):
    if p.is_file() and p.suffix in {".json", ".log", ".csv", ".md", ".txt", ".yaml", ".yml"}:
        s = p.read_text(errors="replace")
        t = sanitize_text(s)
        if t != s:
            p.write_text(t)
            n += 1
print(f"SANITIZED {n} files")
