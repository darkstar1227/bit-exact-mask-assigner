"""Generate the harness-only route-logging copy of the PR tal.py (insert-only patch; never hand-edited).

Every inserted line ends with '# ROUTE-LOG' and only appends host values that the PR code already holds on the host
(len() of tensors, Python ints from the one counts.tolist() transfer, dtypes), so it adds no device reads.
Each anchor must match exactly one line of the input, else the script fails. After writing, the inserted lines are
stripped again and the result must reproduce the input bytes (sha256 printed).
Records (module list ROUTES, one dict per call): route empty|dense|crop, chunks [rowblock|dense per matrix-product
chunk], reason, K, N, npx, work, fast, m0 (largest per-image anchor count), bs, G, pairs, sel, dtype.

usage: python make_route_tal.py PR_tal.py OUT_tal_pr_routes.py   (also PR v3: tal_v3.py tal_v3_routes.py)
"""

import hashlib
import sys

TAG = "  # ROUTE-LOG"
# (anchor line, stripped of surrounding whitespace; text to insert after it; extra indent for block openers)
ANCHORS_PR = [
    ("from .torch_utils import TORCH_1_10, TORCH_1_11, autocast",
     "ROUTES = []  # harness-only: one record per SegTaskAlignedAssigner.pair_overlaps call", 0),
    ("miou = torch.zeros_like(iou)",
     '_rt = {"route": "empty", "chunks": [], "pairs": int(len(b)), "sel": int(len(sel))}; ROUTES.append(_rt)', 0),
    ("K, N, npx, dev = len(key), len(sel), mh * mw, coef.device",
     "_rt.update(K=K, N=N, npx=npx, work=int(work), fast=bool(fast), m0=int(counts[0]), bs=int(self.bs), "
     "G=int(gt_masks.shape[1]))", 0),
    ("if not fast or K * npx <= (1 << 25) + 4 * work:  # little to skip: dense decode is faster",
     '_rt.update(route="dense", reason="not_exact_domain" if not fast else "K*npx<=2^25+4*work")', 4),
    ("L = coef[s, :m] @ proto[o].flatten(2)",
     '_rt["dtype"] = str(L.dtype).replace("torch.", "")', 0),
    ("if fast and L.dtype == torch.half and m * npx >= 1 << 20 and mw <= 2048 and npx < 1 << 24:",
     '_rt["chunks"].append("rowblock")', 4),
    ("pm = L > 0",
     '_rt["chunks"].append("dense")', 0),
    ("else:  # gather only the pixels inside each anchor's box, row by row, from the same logits",
     '_rt.update(route="crop", reason="K*npx>2^25+4*work")', 4),
    ("L = (coef[lo:hi, : counts[lo]] @ proto[order[lo:hi]].flatten(2)).view(-1)  # logits of images lo..hi",
     '_rt["dtype"] = str(L.dtype).replace("torch.", "")', 0),
]

# PR v3 (47ff30051): K/N/npx move before the window setup and `windows` gates it; the record is written after the one
# counts.tolist() transfer, where work and counts are host values (logging earlier would read device tensors).
ANCHORS_V3 = [ANCHORS_PR[0], ANCHORS_PR[1],
    ("work = counts.pop() if windows else 0",
     "_rt.update(K=K, N=N, npx=npx, work=int(work), fast=bool(fast), windows=bool(windows), m0=int(counts[0]), "
     "bs=int(self.bs), G=int(gt_masks.shape[1]))", 0),
    ("if not windows or K * npx <= (1 << 25) + 4 * work:  # little to skip: dense decode is faster",
     '_rt.update(route="dense", reason="not_exact_domain" if not fast else "K*npx<=2^25" if not windows else '
     '"K*npx<=2^25+4*work")', 4),
    *ANCHORS_PR[4:]]
ANCHOR_SETS = {"pr": ANCHORS_PR, "v3": ANCHORS_V3}


def strip(text):
    return "".join(x for x in text.splitlines(keepends=True) if TAG not in x)


def main(src, dst):
    text = open(src, encoding="utf-8").read()
    assert TAG not in text, "input already instrumented"
    lines = text.splitlines(keepends=True)
    # the anchor set whose every anchor matches exactly one line (PR file or v3); none -> fail
    fits = [k for k, A in ANCHOR_SETS.items() if all(sum(x.strip() == an for x in lines) == 1 for an, _, _ in A)]
    if len(fits) != 1:
        for anchor, _, _ in ANCHORS_PR:
            print(f"pr anchor matches {sum(x.strip() == anchor for x in lines)}: {anchor!r}")
        sys.exit(f"no unique anchor set fits {src} (fits: {fits})")
    ins = {}
    for anchor, add, extra in ANCHOR_SETS[fits[0]]:
        hits = [i for i, x in enumerate(lines) if x.strip() == anchor]
        if len(hits) != 1:
            sys.exit(f"anchor matched {len(hits)} lines (need exactly 1): {anchor!r}")
        i = hits[0]
        indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())] + " " * extra
        ins[i] = f"{indent}{add}{TAG}\n"
    out = "".join(x + ins.get(i, "") for i, x in enumerate(lines))
    assert strip(out) == text, "stripping the inserted lines does not reproduce the input"
    compile(out, dst, "exec")  # the instrumented file must at least parse
    open(dst, "w", encoding="utf-8").write(out)
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()
    print(f"ROUTE_TAL set={fits[0]} inserted={len(ins)} src_sha256={h(text)} stripped_sha256={h(strip(out))} out_sha256={h(out)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
