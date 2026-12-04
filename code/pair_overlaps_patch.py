"""Research patch: faster, memory-bounded ``SegTaskAlignedAssigner.pair_overlaps`` with bit-identical results.

Import this file before the model is built (it enables itself on import)::

    import pair_overlaps_patch  # noqa: F401

Opt out with the environment variable ``PAIR_OVERLAPS_PATCH=0``; call ``enable()`` / ``disable()`` at run time.

What it changes: upstream decodes the mask of every selected (ground truth, anchor) pair over the full prototype grid.
This version decodes each selected anchor once and takes one of three routes, chosen once per call: (a) dense, the
upstream decode, for calls of at most ``_DENSE_PIXELS`` anchor pixels and for calls whose crop windows cover more than a
quarter of the anchor pixels; (b) row blocks, a dense variant for FP16 logits with at most ``_ROW_BLOCK_GTS`` gts per
image and large products (threshold and column crop in one in-place pass, the row crop applied to exact per-row
intersection counts from batched matrix products of the ground-truth rows with the predicted rows); (c) crop windows,
which threshold and count only the pixels inside each anchor's crop window, in fixed-size runs planned on the device
(int32 indices and running sums where every flat index fits, else int64). It is a drop-in replacement for the method,
with the same inputs and outputs.

Supported domain (checked on every call from shapes and dtypes only, no device sync; outside it the original method
runs unchanged): the ground-truth masks are bool, as the segmentation loss passes them; the prototype grid has at
most 2**24 pixels, so every count and area is an exact FP32 integer; every grid coordinate is exactly representable
in the box dtype (FP32/FP64: always, given the first bound; FP16: grid side <= 2048; BF16: grid side <= 256); and no
autocast is active on a non-CUDA device type (upstream's ``autocast(False)``
only disables CUDA autocast, so CPU/MPS autocast changes its intersection product). On torch < 2.4, which cannot query
autocast by device type, only CUDA and CPU calls (CPU autocast off) are inside the domain.

Host synchronization: the same reads as upstream (``nonzero``, ``unique``, ``bincount``, the anchor counts) and no
others. The per-image window sums ride on the one host transfer of the anchor counts; the crop runs are planned on the
device from them (``torch.searchsorted`` over the packed window sizes); the row-block route fills ground-truth rows per
chunk with a slice index (never a 0-dim device index); free memory is queried at most once per call.

Why the results are the same bits: the only floating-point step that can change a bit is the logit matrix product
``coef @ proto``. Here it is computed with the same operands, the same row count ``m`` and the same image chunking as
upstream (the upstream budget of ``1 << 27`` elements decides the chunks, whatever the free memory is). Everything
after it (threshold, crop, areas, intersections, IoU division) works on exact integers or follows upstream's order.
The memory tier only sizes counting workspaces (index buffers, row-block products, gt-area chunks), never the logit
product.

If the installed Ultralytics ``pair_overlaps`` is not the expected source (checked by hash), the patch warns and
leaves the original in place.
"""

from __future__ import annotations

import hashlib
import inspect
import os

import numpy as np
import torch
from ultralytics.utils import LOGGER
from ultralytics.utils import tal as _tal
from ultralytics.utils.ops import crop_mask
from ultralytics.utils.torch_utils import autocast

# sha256 prefixes of the accepted upstream sources (inspect.getsource), checked against every PyPI release:
# SegTaskAlignedAssigner.pair_overlaps ac67ed1f... in Ultralytics 8.4.209-8.4.223, and 1cc0e9f7... in 8.4.224-8.4.226
# (#27435: the predicted-mask area summed in FP32, which returns the same bits); TaskAlignedAssigner.pair_overlaps
# 7fb4d060... in all of them.
_EXPECTED = {
    "SegTaskAlignedAssigner.pair_overlaps": {"ac67ed1f75a53c88", "1cc0e9f7551bc6a5"},
    "TaskAlignedAssigner.pair_overlaps": {"7fb4d060c75a684f"},
}
_UPSTREAM_BITS = 27  # upstream's chunk budget: 1 << 27 mask pixels per matrix product
_I32_MAX = 2**31 - 1  # index values must stay below this (minus one grid) to use int32 index tensors
_state = {"orig": None}
_DENSE_PIXELS = 3 << 23  # anchor pixels up to which the dense decode runs whatever the windows hold
_ROW_BLOCK_GTS = 64  # most gts per image for row blocks; their counting grows with gts x anchors
_ROW_BLOCK_MIN = 1 << 20  # fewest mask pixels per product for row blocks; their product size at the least free memory
_FORCE_ROUTE = None  # tests only: "dense" or "window" forces that route (row blocks still need FP16 logits)
_GRID_MAX = 1 << 24  # grid pixels: every count, area and their FP32 conversions stay exact
_ORIGINAL = _tal.SegTaskAlignedAssigner.pair_overlaps  # fallback outside the supported domain


def _supported(proto, pd_bboxes, mask_scale, gt_masks=None):
    """True if this call is inside the domain where the fast routes are proven bit-identical (no device sync).

    Only bool ground-truth masks (what the segmentation loss builds) take the fast routes: they sum mask values in
    other blocks or binarize them, which matches upstream only for 0/1 values, and a value test would need a host
    read. Masks of any other dtype (float, 0/255 uint8, also 0/1 ones) fall back to upstream's code.
    """
    if gt_masks is not None and gt_masks.dtype != torch.bool:
        return False
    mh, mw = proto.shape[-2:]
    if mh * mw > _GRID_MAX:
        return False
    bdt = pd_bboxes.dtype  # upstream stores the scaled crop boxes in this dtype and builds coordinates in it
    if torch.promote_types(bdt, mask_scale.dtype) != bdt:  # upstream's box scatter raises here; let it
        return False
    if not bdt.is_floating_point or max(mh, mw) > round(2 / torch.finfo(bdt).eps):
        return False
    dt = proto.device.type
    try:
        return dt == "cuda" or not torch.is_autocast_enabled(dt)
    except (TypeError, RuntimeError):  # torch < 2.4: no device-type query; only CPU autocast can be checked
        return dt == "cpu" and not torch.is_autocast_cpu_enabled()


def _index_bits(device):
    """Return log2 of the element budget of the integer workspaces (23 to 27), from free memory on CUDA.

    Free memory sizes the index buffers, the grid rows per row-block product and the gt-area chunks only, never the
    logit products. It is queried only where one of these is sized (no driver call on the plain dense route).
    """
    free = torch.cuda.mem_get_info(device)[0] // 2 - (32 << 20) if device.type == "cuda" else 1 << 27
    return min(27, max(23, (max(free, 0) // 4).bit_length() - 1))


def _row_counts(g, p, w, step):
    """Return the sum over grid rows of ``w * (g @ p)`` in FP32, with `step` grid rows per batched matrix product.

    `g` (mh, G, mw) and `p` (mh, mw, m) hold 0/1 values, so each product is an exact count; `w` (mh, 1, m) marks the
    grid rows inside each anchor's box.
    """
    if step >= len(g):
        return torch.bmm(g, p).mul_(w).sum(0, dtype=torch.float)
    k = range(0, len(g), step)
    return sum(torch.bmm(g[i : i + step], p[i : i + step]).mul_(w[i : i + step]).sum(0, dtype=torch.float) for i in k)


def _window_offsets(cum, width, mw, e0, e1):
    """Return each of the packed pixels e0..e1: its window, its index in the window, its offset from the window start.

    Windows are packed row by row without padding; `cum` holds their cumulative sizes from 0 and sets the integer
    dtype, `width` their widths, and `mw` is the grid row length, so the offset is in grid pixels.
    """
    x = torch.arange(e0, e1, device=cum.device, dtype=cum.dtype)
    w = torch.searchsorted(cum, x, right=True, out_int32=cum.dtype == torch.int32).sub_(1)  # skips empty windows
    x -= cum.index_select(0, w)  # index in the window
    wd = width.index_select(0, w)
    d = torch.div(x, wd, rounding_mode="floor").mul_(wd.neg_().add_(mw)).add_(x)  # x + row * (mw - width)
    return w, x, d


def _window_counts(hit, cum, e0, out):
    """Add to `out` the True count of `hit` per window; `hit` holds packed pixels e0.. and `cum` the window starts.

    `cum` holds one more entry than `out`; windows may start before or end after the pixels of `hit`. A run holds at
    most 2**22 pixels, so the int32 running sums are exact.
    """
    n = len(hit)
    cs = torch.zeros(n + 1, dtype=torch.int32, device=hit.device)
    cs[1:] = hit.cumsum(0, dtype=torch.int32)
    out += cs.index_select(0, (cum[1:] - e0).clamp_(0, n)) - cs.index_select(0, (cum[:-1] - e0).clamp_(0, n))


def _digest(fn):
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]


def pair_overlaps(self, indices, gt_bboxes, pd_bboxes, scores, labels, pd_coef, mask_scale, proto, gt_masks):
    """Return (IoU + mask IoU) / 2 per pair; mask IoU only for each gt's 3 * topk best box-metric pairs, else 0."""
    if not _supported(proto, pd_bboxes, mask_scale, gt_masks):
        return _ORIGINAL(self, indices, gt_bboxes, pd_bboxes, scores, labels, pd_coef, mask_scale, proto, gt_masks)
    b, g, a = indices
    iou = _tal.TaskAlignedAssigner.pair_overlaps(self, indices, gt_bboxes, pd_bboxes)
    dense = iou.new_zeros(self.bs, self.n_max_boxes, pd_bboxes.shape[1])
    # Box alignment metric of each pair; eps keeps zero-metric pairs selectable
    metric = scores[b, a, labels[b, g, 0].long()].pow(self.alpha) * iou.pow(self.beta) + self.eps
    dense.view(-1).scatter_(0, (b * self.n_max_boxes + g) * dense.shape[-1] + a, metric)
    top = dense.topk(min(3 * self.topk, dense.shape[-1]), dim=-1).indices
    sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1)
    miou = torch.zeros_like(iou)
    if len(sel):  # decode each selected anchor's mask once, packed into per-image slots
        na, (mh, mw) = dense.shape[-1], proto.shape[-2:]
        key, inv = (b[sel] * na + a[sel]).unique(return_inverse=True)
        ub, ua = key // na, key % na
        n = torch.bincount(ub, minlength=self.bs)
        slot = torch.arange(len(key), device=key.device) - (n.cumsum(0) - n)[ub]
        order = n.argsort(descending=True)  # images by anchor count, so each chunk pads only to its own largest
        r, cnt = order.argsort()[ub], n[order]  # image rank of each anchor; anchors per image rank
        K, N, npx, dev = len(key), len(sel), mh * mw, pd_coef.device
        force = _FORCE_ROUTE
        # Up to _DENSE_PIXELS anchor pixels the dense decode runs whatever the windows hold, so the windows are
        # computed only above it
        windows = force == "window" or (force != "dense" and K * npx > _DENSE_PIXELS)
        bits = None  # log2 of the index buffer budget, queried at most once per call
        sb = pd_bboxes[ub, ua] * mask_scale[ub]  # scaled boxes, for the box buffer and the crop windows
        host = cnt  # what the route decision and the crop runs need, copied in one transfer
        if windows:  # crop windows of the scaled boxes, rounded to pd_bboxes.dtype as upstream's box buffer rounds them
            c = sb.to(pd_bboxes.dtype).ceil().clamp(min=0)
            c[:, 0::2].clamp_(max=mw)  # scalar bounds: no tensor to upload
            c[:, 1::2].clamp_(max=mh)
            wd, ht = (c[:, 2:] - c[:, :2]).nan_to_num().clamp(min=0).long().unbind(1)  # kept columns / rows
            wh = wd * ht  # window pixels per anchor; only their sums join the transfer
            host = torch.cat([cnt, torch.zeros_like(cnt).index_add_(0, r, wh), wh[inv].sum()[None]])
        host = host.tolist()  # one host transfer
        counts = host[: self.bs]
        wimg = host[self.bs : 2 * self.bs]  # window pixels of each image rank's anchors (crop windows only)
        wpix = sum(wimg) + host[-1] if windows else 0  # window pixels to gather: of the anchors and selected pairs
        coef = pd_coef.new_zeros(self.bs, counts[0], pd_coef.shape[-1])
        boxes = pd_bboxes.new_zeros(self.bs, counts[0], 4)
        row = (r * counts[0] + slot)[:, None]
        coef.view(-1, coef.shape[-1]).scatter_(0, row.expand(-1, coef.shape[-1]), pd_coef[ub, ua])
        boxes.view(-1, 4).scatter_(0, row.expand(-1, 4), sb)
        i, chunks = 0, []
        # Upstream's chunks: images in rank order, (1 << 27) // (m * npx) per chunk, m = anchor count of the first one.
        # The memory tier (_index_bits) sizes counting workspaces only; these logit-product chunks never depend on it.
        while i < self.bs and counts[i]:
            chunks.append((i, min(self.bs, i + max(1, (1 << _UPSTREAM_BITS) // (counts[i] * npx)))))
            i = chunks[-1][1]
        if not windows or (force != "window" and K * npx <= 4 * wpix):  # little to skip: dense decode is faster
            dtype = torch.half if proto.device.type == "cuda" else torch.float
            ious = iou.new_zeros(self.bs, gt_masks.shape[1], counts[0])  # gt_masks may exceed n_max_boxes
            G = gt_masks.shape[1]  # row blocks count every gt against every anchor: few gts only
            for lo, hi in chunks:
                m, s = counts[lo], slice(lo, hi)
                o = order[s]
                # the only floating-point step: same operands and shape as upstream
                L = coef[s, :m] @ proto[o].flatten(2)
                rows_ok = G <= _ROW_BLOCK_GTS and m * npx >= _ROW_BLOCK_MIN and mw <= 2048 and npx < 1 << 24
                if L.dtype == torch.half and rows_ok:
                    # Row blocks (FP16 logits only; with FP32 logits the plain dense code below is faster): threshold
                    # and column crop in one in-place pass; the row crop is applied to the exact per-row intersection
                    # counts; a ones row in place of a ground truth gives the cropped area.
                    C = hi - lo
                    x1, y1, x2, y2 = boxes[s, :m].unbind(-1)
                    cx = torch.arange(mw, device=dev, dtype=x1.dtype)  # as upstream crop_mask builds them
                    cy = torch.arange(mh, device=dev, dtype=x1.dtype)
                    colthr = torch.where((cx >= x1[..., None]) & (cx < x2[..., None]), 0.0, float("inf"))
                    rows = ((cy >= y1[..., None]) & (cy < y2[..., None])).to(L.dtype).transpose(1, 2)[:, :, None]
                    pm = L.view(C, m, mh, mw).gt_(colthr.to(L.dtype)[:, :, None])  # 0/1, outside columns cleared
                    step = _ROW_BLOCK_MIN // ((G + 1) * m)  # grid rows per product with the least free memory
                    if step < mh:  # else one product per image at any tier, so free memory is not queried
                        bits = bits or _index_bits(dev)
                        step = max(1, (1 << (bits - 3)) // ((G + 1) * m))  # bounds the row table
                    nj = C if G + 1 <= m else 1  # images per gt buffer, which is then no larger than the logits
                    gj, garea, acc = L.new_empty(nj, G + 1, mh, mw), [], []
                    gjt, pmt = gj.transpose(1, 2), pm.permute(0, 2, 3, 1)  # (nj, mh, G + 1, mw), (C, mh, mw, m)
                    with autocast(False):  # counts <= mw <= 2048 are exact in FP16; sums over rows are exact in FP32
                        for j in range(0, C, nj):
                            gj[:, :G], gj[:, G] = gt_masks[o[j : j + nj]], 1  # a slice: a 0-dim index would sync
                            garea.append(gj[:, :G].flatten(2).sum(-1, dtype=torch.float))
                            acc += [_row_counts(gjt[u], pmt[j + u], rows[j + u], step) for u in range(nj)]
                    garea, acc = torch.cat(garea), torch.stack(acc)
                    inter = acc[:, :G]
                    ious[s, :, :m] = inter / (garea[..., None] + acc[:, G:] - inter).clamp(min=1)
                    continue
                pm = L > 0
                del L  # free the logits before the crop
                pm = crop_mask(pm.view(-1, mh, mw), boxes[s, :m].reshape(-1, 4)).view(pm.shape)
                gmc, pmt = gt_masks[o].flatten(2).to(dtype), pm.to(dtype).transpose(1, 2)
                with autocast(False):  # intersections over <=2048-pixel blocks are exact FP16 integers, unlike BF16
                    inter = sum((gmc[..., k : k + 2048] @ pmt[:, k : k + 2048]).float() for k in range(0, npx, 2048))
                # #27435's FP32 area: exact, since npx <= 2**24 keeps every partial sum an exact integer
                union = gmc.sum(-1, dtype=torch.float)[..., None] + pmt.sum(1, dtype=torch.float)[:, None] - inter
                ious[s, :, :m] = inter / union.clamp(min=1)
            miou.scatter_(0, sel, ious[r[inv], g[sel], slot[inv]])
        else:  # gather only the pixels inside each anchor's box, row by row, from the same logits
            g0 = c[:, 1].nan_to_num().long() * mw + c[:, 0].nan_to_num().long()  # first kept pixel
            pos = (cnt.cumsum(0) - cnt)[r] + slot  # anchor row in image-rank order
            gs, ws, hs, rs, ss = torch.empty(5, K, dtype=torch.long, device=dev).index_copy_(
                1, pos, torch.stack([g0, wd, ht, r, slot])
            )  # grid start, width, height, image rank, slot, sorted by `pos`
            pa = pos[inv]
            pp = pa.argsort()
            pa = pa[pp]
            nA, nP = sum(wimg), host[-1]  # window pixels of the anchors and of the selected pairs
            bits = _index_bits(dev)  # memory tier: sizes the index runs and gt-area chunks only
            gi = (order[r[inv]] * gt_masks.shape[1] + g[sel])[pp]  # gt_masks may exceed n_max_boxes
            offs, fs = np.cumsum([0, *counts]).tolist(), torch.empty(2, K, dtype=torch.long, device=dev)
            for lo, hi in chunks:  # per sorted anchor: its chunk's first image rank and anchor count (Python scalars)
                fs[0, offs[lo] : offs[hi]], fs[1, offs[lo] : offs[hi]] = lo, counts[lo]
            ls = ((rs - fs[0]) * fs[1] + ss) * npx + gs  # logit start
            # int32 indices when every flat index (and its running offsets) fits, else int64
            lim, lmax = _I32_MAX - npx, max(counts[lo] * (hi - lo) * npx for lo, hi in chunks)
            gflat = gt_masks.reshape(-1)
            iA = torch.int32 if max(lmax, nA) < lim else torch.long
            iP = torch.int32 if max(gflat.numel(), nA, nP) < lim else torch.long
            # Windows packed row by row without padding: their starts are exact integer sums on the device; runs of
            # the packed pixels are planned from the per-image sums already on the host (no further transfer)
            z = cnt.new_zeros(1)
            cA = torch.cat([z, (ws * hs).cumsum(0)]).to(iA)
            cP = torch.cat([z, (ws[pa] * hs[pa]).cumsum(0)]).to(iP)
            ls, wA, wP = ls.to(iA), ws.to(iA), ws[pa].to(iP)
            gst, wst = (gi * npx + gs[pa]).to(iP), cA[pa].to(iP)  # per pair: gt mask start, window start
            win, apx = torch.empty(nA, dtype=torch.bool, device=dev), torch.zeros(K, dtype=torch.int32, device=dev)
            eoff, cap = np.cumsum([0, *wimg]).tolist(), 1 << (bits - 5)  # first pixel per image rank, run size
            for lo, hi in chunks:
                L = (coef[lo:hi, : counts[lo]] @ proto[order[lo:hi]].flatten(2)).view(-1)  # logits of images lo..hi
                for e0 in range(eoff[lo], eoff[hi], cap):
                    a, _, d = _window_offsets(cA, wA, mw, e0, min(e0 + cap, eoff[hi]))
                    win[e0 : e0 + len(d)] = v = L.index_select(0, d.add_(ls.index_select(0, a))) > 0
                    _window_counts(v, cA[offs[lo] : offs[hi] + 1], e0, apx[offs[lo] : offs[hi]])
                del L  # free this chunk's logits before the next product and the pair loop
            inter = torch.zeros(N, dtype=torch.int32, device=dev)
            for e0 in range(0, nP, cap):
                p, k, d = _window_offsets(cP, wP, mw, e0, min(e0 + cap, nP))
                hit = gflat.index_select(0, d.add_(gst.index_select(0, p))) != 0
                hit &= win.index_select(0, k.add_(wst.index_select(0, p)))
                _window_counts(hit, cP, e0, inter)
            gr = gt_masks.reshape(-1, npx).split(max(1, (1 << bits) // npx))  # areas of all masks: no unique, no sync
            garea = torch.cat([q.sum(-1, dtype=torch.float) for q in gr])[gi]
            inter, apx = inter.float(), apx.float()[pa]
            miou[sel[pp]] = (inter / (garea + apx - inter).clamp(min=1)).to(miou.dtype)  # upstream casts on store
    return (iou + miou) / 2


def enable():
    """Replace SegTaskAlignedAssigner.pair_overlaps; returns True if the patch is active."""
    cls = _tal.SegTaskAlignedAssigner
    if _state["orig"] is not None:
        return True
    try:
        found = {
            "SegTaskAlignedAssigner.pair_overlaps": _digest(cls.pair_overlaps),
            "TaskAlignedAssigner.pair_overlaps": _digest(_tal.TaskAlignedAssigner.pair_overlaps),
        }
    except (OSError, TypeError) as e:
        found = {"error": repr(e)}
    if found.keys() != _EXPECTED.keys() or any(found[k] not in v for k, v in _EXPECTED.items()):
        LOGGER.warning(f"pair_overlaps_patch: unexpected Ultralytics source {found}; original method left in place")
        return False
    _state["orig"] = cls.pair_overlaps
    cls.pair_overlaps = pair_overlaps
    LOGGER.info("pair_overlaps_patch: enabled (SegTaskAlignedAssigner.pair_overlaps, bit-identical to upstream)")
    return True


def disable():
    """Restore the original method."""
    if _state["orig"] is not None:
        _tal.SegTaskAlignedAssigner.pair_overlaps = _state["orig"]
        _state["orig"] = None
        LOGGER.info("pair_overlaps_patch: disabled (original method restored)")


if os.environ.get("PAIR_OVERLAPS_PATCH", "1") != "0":
    enable()
