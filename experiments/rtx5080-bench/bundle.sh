#!/bin/bash
# Build the RTX 5080 benchmark bundle for PR #27495 (runs locally, never on the target).
#
# usage: PR_REPO=<path to an ultralytics clone/worktree that has the commits> ./bundle.sh [OUT_DIR]
#   env: MAIN=d0a5f0415 PR=e50a0adc9 (commit ids), V3=47ff30051 (PR v3, pass 2: arms/tal_v3.py + its route-logging
#        copy, and trees/v3 = git archive of V3 for train_ab; V3= (empty) leaves it out),
#        ORIG=abbb1d5f6 (pass 3: parent of the #27435 merge 8d8ed2fb0; its tal.py = v8.4.220's = the paper's
#        'original' arm, sha256 f4a1d6ef...; trees/orig = trees/main with that tal.py, so orig and main differ only in
#        the #27435 line; ORIG= (empty) leaves it out), VAR=<path to tal_var.py> (sync study prototype),
#        ASSETS=<dir with yolo26n-seg.pt and coco128-seg.zip> (downloaded once into it if missing),
#        PY=<python used only to run the two generator scripts; any python3 >= 3.8>
# SpaceNet 7 data is NOT bundled (about 15 GB extracted, public, CC BY-SA 4.0): scripts/sn7_convert.py and sn7_stats.py
# travel with the scripts (the cp globs below pick them up); see SETTINGS.md section 'SpaceNet 7'.
# Output: OUT_DIR/bench5080.tar.gz (+ .sha256) and the unpacked tree OUT_DIR/bench5080/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${PR_REPO:?set PR_REPO to the ultralytics checkout that contains the main and PR commits}"
MAIN=${MAIN:-d0a5f0415}; PR=${PR:-e50a0adc9}; V3=${V3-47ff30051}; ORIG=${ORIG-abbb1d5f6}; PR27435=8d8ed2fb0
VAR=${VAR:-$HERE/../sync-research-2026-12-03/proto/tal_var.py}
ASSETS=${ASSETS:-${XDG_CACHE_HOME:-$HOME/.cache}/bench5080-assets}
PY=${PY:-python3}
OUT=${1:-${TMPDIR:-/tmp}/bench5080-build}
W=$OUT/bench5080
WEIGHTS_URL=https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt
DATA_URL=https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip

rm -rf "$W"; mkdir -p "$W"/{trees,arms,assets,scripts,shims}
MAIN_FULL=$(git -C "$PR_REPO" rev-parse "$MAIN^{commit}"); PR_FULL=$(git -C "$PR_REPO" rev-parse "$PR^{commit}")
git -C "$PR_REPO" merge-base --is-ancestor "$MAIN_FULL" "$PR_FULL" || { echo "PR is not based on MAIN"; exit 1; }
V3_FULL=""
if [ -n "$V3" ]; then
  V3_FULL=$(git -C "$PR_REPO" rev-parse "$V3^{commit}")
  git -C "$PR_REPO" merge-base --is-ancestor "$MAIN_FULL" "$V3_FULL" || { echo "V3 is not based on MAIN"; exit 1; }
fi
ORIG_FULL=""
if [ -n "$ORIG" ]; then  # orig must be the #27435 parent and differ from main's tal.py by that one line only
  ORIG_FULL=$(git -C "$PR_REPO" rev-parse "$ORIG^{commit}")
  [ "$(git -C "$PR_REPO" rev-parse "$PR27435^1")" = "$ORIG_FULL" ] || { echo "ORIG is not the parent of $PR27435"; exit 1; }
  git -C "$PR_REPO" merge-base --is-ancestor "$ORIG_FULL" "$MAIN_FULL" || { echo "ORIG is not an ancestor of MAIN"; exit 1; }
  ns=$(git -C "$PR_REPO" diff --numstat "$ORIG_FULL" "$MAIN_FULL" -- ultralytics/utils/tal.py | cut -f1,2 | tr '\t' ' ')
  [ "$ns" = "1 1" ] || { echo "orig vs main tal.py diff is not one line: '$ns'"; exit 1; }
  [ "$(git -C "$PR_REPO" diff --numstat "$PR27435^1" "$PR27435" -- ultralytics/utils/tal.py | cut -f1,2 | tr '\t' ' ')" = "1 1" ] \
    || { echo "#27435 is not a one-line tal.py change"; exit 1; }
fi

# 1) ultralytics trees (package directory only; used as PYTHONPATH overlays)
for t in main pr; do
  c=$MAIN_FULL; [ $t = pr ] && c=$PR_FULL
  mkdir -p "$W/trees/$t"; git -C "$PR_REPO" archive "$c" ultralytics | tar -x -C "$W/trees/$t"
  cp "$W/trees/$t/ultralytics/utils/tal.py" "$W/arms/tal_$t.py"
done
# 2) generated arm files: route-logging PR copy, sync-study 'rec'
cp "$VAR" "$W/arms/tal_var.py"
"$PY" "$HERE/scripts/make_route_tal.py" "$W/arms/tal_pr.py" "$W/arms/tal_pr_routes.py" | tee "$W/arms/make_route_tal.log"
"$PY" "$HERE/scripts/make_rec_tal.py" "$W/arms/tal_var.py" "$W/arms/tal_rec.py" | tee "$W/arms/make_rec_tal.log"
if [ -n "$V3_FULL" ]; then  # PR v3: arm file + route-logging copy + tree (train_ab)
  mkdir -p "$W/trees/v3"; git -C "$PR_REPO" archive "$V3_FULL" ultralytics | tar -x -C "$W/trees/v3"
  git -C "$PR_REPO" show "$V3_FULL:ultralytics/utils/tal.py" > "$W/arms/tal_v3.py"
  "$PY" "$HERE/scripts/make_route_tal.py" "$W/arms/tal_v3.py" "$W/arms/tal_v3_routes.py" | tee "$W/arms/make_route_tal_v3.log"
fi
if [ -n "$ORIG_FULL" ]; then  # pre-#27435 original: arm file + main tree with that tal.py
  git -C "$PR_REPO" show "$ORIG_FULL:ultralytics/utils/tal.py" > "$W/arms/tal_orig.py"
  cp -R "$W/trees/main" "$W/trees/orig"; cp "$W/arms/tal_orig.py" "$W/trees/orig/ultralytics/utils/tal.py"
fi
for t in rec pr_routes; do
  cp -R "$W/trees/pr" "$W/trees/$t"; cp "$W/arms/tal_$t.py" "$W/trees/$t/ultralytics/utils/tal.py"
done
# 3) scripts
cp "$HERE"/scripts/*.py "$HERE"/scripts/*.sh "$W/scripts/"; chmod +x "$W"/scripts/*.sh
cp -R "$HERE/shims/polars" "$W/shims/"
# 4) assets (the target has no network for this): weights + coco128-seg
mkdir -p "$ASSETS"
for u in $WEIGHTS_URL $DATA_URL; do
  f=$ASSETS/$(basename "$u"); [ -s "$f" ] || curl -fsSL --retry 3 -o "$f" "$u"; cp "$f" "$W/assets/"
done
# 5) manifest
"$PY" - "$W" "$MAIN_FULL" "$PR_FULL" "$WEIGHTS_URL" "$DATA_URL" "$V3_FULL" "$ORIG_FULL" <<'EOF'
import hashlib, json, sys, datetime
from pathlib import Path
w, main, pr, wu, du, v3, orig = Path(sys.argv[1]), *sys.argv[2:]
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
m = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
         commits=dict(main=main, pr=pr, rec_base="a49c25ce7 (sync-study prototype tal_var.py is the PR file at "
                      "a49c25ce7 plus switchable variants; a49c25ce7 differs from the PR head only in the torch<2.4 "
                      "autocast fallback of _exact_domain, not reached with CUDA torch>=2.4)",
                      **({"v3": v3} if v3 else {}),
                      **({"orig": orig, "orig_note": "parent of the #27435 merge 8d8ed2fb0 (ultralytics 8.4.223); its "
                          "tal.py equals v8.4.220's (paper 'original' arm, f4a1d6ef...); trees/orig = trees/main with "
                          "this tal.py"} if orig else {})),
         tal_sha256={p.stem: h(p) for p in sorted((w / "arms").glob("tal_*.py"))},
         tree_tal_sha256={t.name: h(t / "ultralytics/utils/tal.py") for t in sorted((w / "trees").iterdir())},
         ultralytics_version={t.name: next(l.split('"')[1] for l in (t / "ultralytics/__init__.py").read_text()
                                           .splitlines() if l.startswith("__version__"))
                              for t in sorted((w / "trees").iterdir())},
         assets={p.name: dict(sha256=h(p), bytes=p.stat().st_size) for p in sorted((w / "assets").iterdir())},
         asset_urls=[wu, du],
         scripts_sha256={p.name: h(p) for p in sorted((w / "scripts").iterdir())})
for t, a in (("main", "tal_main"), ("pr", "tal_pr"), ("rec", "tal_rec"), ("pr_routes", "tal_pr_routes"),
             *((("v3", "tal_v3"),) if v3 else ()), *((("orig", "tal_orig"),) if orig else ())):
    assert m["tree_tal_sha256"][t] == m["tal_sha256"][a], t
(w / "MANIFEST.json").write_text(json.dumps(m, indent=1))
print(json.dumps({k: m[k] for k in ("commits", "tal_sha256", "ultralytics_version")}, indent=1))
EOF
COPYFILE_DISABLE=1 tar --no-xattrs -C "$OUT" -czf "$OUT/bench5080.tar.gz" bench5080
(cd "$OUT" && shasum -a 256 bench5080.tar.gz > bench5080.tar.gz.sha256 2>/dev/null || sha256sum bench5080.tar.gz > bench5080.tar.gz.sha256)
du -sh "$OUT/bench5080.tar.gz" "$W"
echo "BUNDLE_OK $OUT/bench5080.tar.gz"
