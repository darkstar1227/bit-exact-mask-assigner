"""Convert the SpaceNet 7 (SN7) training tarball contents into two YOLO instance-segmentation datasets.

Pure python + numpy + cv2 (no geo library, no PyYAML). Input: the extracted `train/` directory, per AOI
  <AOI>/images/global_monthly_YYYY_MM_mosaic_<AOI>.tif                    (GeoTIFF, 1024x1024, 4 band RGB+alpha)
  <AOI>/labels_match_pix/global_monthly_YYYY_MM_mosaic_<AOI>_Buildings.geojson   (pixel coordinates)
  <AOI>/UDM_masks/global_monthly_YYYY_MM_mosaic_<AOI>_UDM.tif             (cloud mask, used only to pick months)

Choices (all recorded in OUT/manifest.json):
  * Split by AOI (fixed seed): --val_frac of the AOIs go to val, the rest to train; an AOI is never in both.
  * Benchmark subset: --months_per_aoi months per AOI. The AOI's months (those that have image and labels) are cut into
    that many equal consecutive windows; from each window the month closest to the window centre is taken, unless its
    cloud fraction (UDM > 0) exceeds --max_cloud and another month of the window is clearer (then the clearest month
    within the window among those <= --max_cloud closest to the centre, else the clearest).
  * Polygons: Polygon -> its outer ring (holes ignored, counted). MultiPolygon -> every part's outer ring becomes its own
    instance (counted). Closing duplicate vertex removed; < 3 distinct vertices or zero area -> dropped (counted).
  * Clipping: Sutherland-Hodgman against the image (full variant) or tile rectangle (tile variant). For a concave polygon
    that straddles a tile edge this can leave zero-width bridges, which do not change the area. Full variant: no area
    threshold (only zero area after clipping is dropped). Tile variant: a piece that was cut by a tile edge and has an area
    < 3 px^2 is dropped (counted); polygons that lie wholly inside a tile are kept at any size, so the two variants hold
    the same tiny buildings. Tiles without any instance are kept as background images.
  * Image sizes: most are 1024x1024 but some are 1023 px high (sizes are counted in the manifest). The tile variant pads
    such images with black on the bottom/right to a multiple of the tile size (no pixel is lost); the full variant keeps
    the native size.
  * Images are written as 3-channel PNG (cv2.imwrite, compression 1) so every consumer sees the same RGB data.
Variants: full (1024x1024 images, train at imgsz 1024) and tiles512 (non-overlapping 512x512 tiles, imgsz 512).
usage: python sn7_convert.py SRC_TRAIN_DIR OUT_DIR [--seed 0] [--val_frac 0.2] [--months_per_aoi 2] [--tile 512]
"""

import argparse
import json
import os
import random
import re
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # SN7 GeoTIFF tags make libtiff warn on every read
import cv2  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--val_frac", type=float, default=0.2)
ap.add_argument("--months_per_aoi", type=int, default=2)
ap.add_argument("--max_cloud", type=float, default=0.05)
ap.add_argument("--tile", type=int, default=512)
ap.add_argument("--max_aois", type=int, default=0, help="debug: only the first N AOIs after sorting (0 = all)")
a = ap.parse_args()
src, out = Path(a.src), Path(a.out)
MON = re.compile(r"global_monthly_(\d{4}_\d{2})_mosaic_(.+)_Buildings\.geojson$")


def area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clip_rect(poly, x0, y0, x1, y1):
    """Sutherland-Hodgman clip of an (n,2) polygon to the axis-aligned rectangle."""
    for axis, lim, keep_lt in ((0, x1, True), (0, x0, False), (1, y1, True), (1, y0, False)):
        if len(poly) == 0:
            break
        inside = (poly[:, axis] <= lim) if keep_lt else (poly[:, axis] >= lim)
        res = []
        for i in range(len(poly)):
            p, q = poly[i], poly[(i + 1) % len(poly)]
            ip, iq = inside[i], inside[(i + 1) % len(poly)]
            if ip != iq:
                t = (lim - p[axis]) / (q[axis] - p[axis])
                pt = p + t * (q - p)
                pt[axis] = lim
                res.append(pt)
            if iq:
                res.append(q)
        poly = np.array(res, dtype=np.float64).reshape(-1, 2)
    return poly


def read_polys(path, cnt):
    """Outer rings from one geojson; updates the counters in cnt."""
    polys = []
    for f in json.load(open(path)).get("features", []):
        g = f.get("geometry") or {}
        t = g.get("type")
        cnt["features"] += 1
        if t == "Polygon":
            parts = [g["coordinates"]]
        elif t == "MultiPolygon":
            parts = g["coordinates"]
            cnt["multipolygons"] += 1
            cnt["multipolygon_parts"] += len(parts)
        else:
            cnt["other_geometry"] += 1
            continue
        for rings in parts:
            if len(rings) > 1:
                cnt["holes_ignored"] += len(rings) - 1
            p = np.array([c[:2] for c in rings[0]], dtype=np.float64).reshape(-1, 2)
            if len(p) > 1 and np.array_equal(p[0], p[-1]):
                p = p[:-1]
            if len(p) < 3 or abs(area(p)) == 0.0:
                cnt["dropped_degenerate"] += 1
                continue
            polys.append(p)
    return polys


def cloud_fraction(aoi_dir, month, aoi):
    f = aoi_dir / "UDM_masks" / f"global_monthly_{month}_mosaic_{aoi}_UDM.tif"
    if not f.exists():
        return None
    m = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
    return None if m is None else float((m > 0).mean())


def pick_months(aoi_dir, aoi, months):
    n, k = len(months), a.months_per_aoi
    chosen = []
    for w in range(k):
        lo, hi = w * n // k, (w + 1) * n // k
        idx = list(range(lo, hi))
        centre = (lo + hi - 1) / 2
        idx.sort(key=lambda i: abs(i - centre))
        cf = {i: cloud_fraction(aoi_dir, months[i], aoi) for i in idx}
        ok = [i for i in idx if cf[i] is None or cf[i] <= a.max_cloud]
        i = ok[0] if ok else min(idx, key=lambda j: cf[j])
        chosen.append((months[i], cf[i]))
    return chosen


def write_label(path, polys, size):
    lines = []
    for p in polys:
        q = np.clip(p / size, 0.0, 1.0)
        lines.append("0 " + " ".join(f"{v:.6f}" for v in q.reshape(-1)))
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


aois = sorted(d.name for d in src.iterdir() if (d / "labels_match_pix").is_dir())
if a.max_aois:
    aois = aois[: a.max_aois]
rng = random.Random(a.seed)
order = aois[:]
rng.shuffle(order)
n_val = max(1, round(a.val_frac * len(aois)))
split_of = {x: "val" for x in order[:n_val]} | {x: "train" for x in order[n_val:]}
for v in ("full", f"tiles{a.tile}"):
    for s in ("train", "val"):
        for k in ("images", "labels"):
            (out / v / k / s).mkdir(parents=True, exist_ok=True)

zero = lambda: dict(features=0, multipolygons=0, multipolygon_parts=0, holes_ignored=0, dropped_degenerate=0,
                    dropped_zero_area_after_clip=0, dropped_zero_area_piece=0, dropped_clipped_piece_lt3px2=0,
                    instances_written=0)
counts = {"full": zero(), f"tiles{a.tile}": zero()}
manifest = dict(seed=a.seed, val_frac=a.val_frac, months_per_aoi=a.months_per_aoi, max_cloud=a.max_cloud, tile=a.tile,
                aois={s: sorted(x for x in aois if split_of[x] == s) for s in ("train", "val")}, files=[], image_size={})
empty_tiles = 0
for aoi in aois:
    d, split = src / aoi, split_of[aoi]
    months = sorted(m.group(1) for f in (d / "labels_match_pix").glob("*_Buildings.geojson")
                    if (m := MON.search(f.name)) and (d / "images" / f"global_monthly_{m.group(1)}_mosaic_{aoi}.tif").exists())
    for month, cf in pick_months(d, aoi, months):
        stem = f"{aoi}__{month}"
        img = cv2.imread(str(d / "images" / f"global_monthly_{month}_mosaic_{aoi}.tif"), cv2.IMREAD_COLOR)
        assert img is not None and img.ndim == 3 and img.shape[2] == 3, (aoi, month)
        H, W = img.shape[:2]
        manifest["image_size"][f"{W}x{H}"] = manifest["image_size"].get(f"{W}x{H}", 0) + 1
        cnt_read = zero()
        polys = read_polys(d / "labels_match_pix" / f"global_monthly_{month}_mosaic_{aoi}_Buildings.geojson", cnt_read)
        for v in counts:  # read-level counters are shared by both variants (same source file)
            for k in ("features", "multipolygons", "multipolygon_parts", "holes_ignored", "dropped_degenerate"):
                counts[v][k] += cnt_read[k]
        # full variant
        cv2.imwrite(str(out / "full/images" / split / f"{stem}.png"), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        keep = []
        for p in polys:
            c = clip_rect(p, 0, 0, W, H)
            if len(c) >= 3 and abs(area(c)) > 1e-9:  # no area threshold in the full variant: tiny buildings are kept
                keep.append(c)
            else:
                counts["full"]["dropped_zero_area_after_clip"] += 1
        write_label(out / "full/labels" / split / f"{stem}.txt", keep, np.array([W, H], dtype=np.float64))
        counts["full"]["instances_written"] += len(keep)
        # tile variant
        T, tv = a.tile, f"tiles{a.tile}"
        Hp, Wp = -(-H // T) * T, -(-W // T) * T  # a few SN7 images are 1023 px high: pad bottom/right with black
        timg = cv2.copyMakeBorder(img, 0, Hp - H, 0, Wp - W, cv2.BORDER_CONSTANT, value=0) if (Hp, Wp) != (H, W) else img
        n_in_tiles = 0
        for r in range(Hp // T):
            for c0 in range(Wp // T):
                x0, y0 = c0 * T, r * T
                tp = []
                for p in polys:
                    if p[:, 0].max() < x0 or p[:, 0].min() > x0 + T or p[:, 1].max() < y0 or p[:, 1].min() > y0 + T:
                        continue
                    c = clip_rect(p, x0, y0, x0 + T, y0 + T)
                    ac = abs(area(c)) if len(c) >= 3 else 0.0
                    if ac <= 1e-9:  # polygon only touches the tile edge or lies outside
                        counts[tv]["dropped_zero_area_piece"] += 1
                    elif ac >= 3.0 or ac >= abs(area(p)) - 1e-9:  # pieces cut by a tile edge need >= 3 px^2; uncut polygons stay
                        tp.append(c - np.array([x0, y0]))
                    else:
                        counts[tv]["dropped_clipped_piece_lt3px2"] += 1
                tstem = f"{stem}_r{r}c{c0}"
                cv2.imwrite(str(out / tv / "images" / split / f"{tstem}.png"), timg[y0:y0 + T, x0:x0 + T],
                            [cv2.IMWRITE_PNG_COMPRESSION, 1])
                write_label(out / tv / "labels" / split / f"{tstem}.txt", tp, float(T))
                counts[tv]["instances_written"] += len(tp)
                empty_tiles += len(tp) == 0
        manifest["files"].append(dict(aoi=aoi, split=split, month=month, cloud_fraction=cf, size=[W, H],
                                      polygons_read=len(polys), instances_full=len(keep)))
manifest["counts"] = counts
manifest["empty_tiles"] = empty_tiles
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))
for v in ("full", f"tiles{a.tile}"):  # Ultralytics-style dataset yaml, absolute path, one class
    (out / f"sn7_{v}.yaml").write_text(f"path: {(out / v).resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: building\n")
print("CONVERTED", json.dumps(dict(aois=len(aois), train_aois=len(manifest["aois"]["train"]),
                                   val_aois=len(manifest["aois"]["val"]), files=len(manifest["files"]),
                                   image_sizes=manifest["image_size"], empty_tiles=empty_tiles, counts=counts)))
