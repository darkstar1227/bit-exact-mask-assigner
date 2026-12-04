"""Research patch: faster, memory-bounded ``SegTaskAlignedAssigner.pair_overlaps`` with bit-identical results.

Import this file before the model is built (it enables itself on import)::

    import pair_overlaps_patch  # noqa: F401

Opt out with the environment variable ``PAIR_OVERLAPS_PATCH=0``; call ``enable()`` / ``disable()`` at run time.

What it changes: upstream decodes the mask of every selected (ground truth, anchor) pair over the full prototype grid.
This version decodes each selected anchor once, then either (a) a dense "row-block" route (large boxes, FP16 logits
only: threshold and column crop in one in-place pass, the row crop applied to exact per-row intersection counts from
batched matrix products of the ground-truth rows with the predicted rows; FP32 logits keep the plain dense code, which
is faster there) or (b) only touches the pixels inside each anchor's crop window (small boxes; int32 indices and int32
running sums where every flat index fits, else int64). It is a drop-in replacement for the method, with the same
inputs and outputs. Ground-truth masks must be binary (0/1 or bool).

Supported domain (checked on every call from shapes and dtypes only, no device sync; outside it the original method
runs unchanged): the prototype grid has at most 2**24 pixels, so every count and area is an exact FP32 integer; every
grid coordinate is exactly representable in the box dtype (FP32/FP64: always, given the first bound; FP16: grid side
<= 2048; BF16: grid side <= 256); and no autocast is active on a non-CUDA device type (upstream's ``autocast(False)``
only disables CUDA autocast, so CPU/MPS autocast changes its intersection product).

Why the results are the same bits: the only floating-point step that can change a bit is the logit matrix product
``coef @ proto``. Here it is computed with the same operands, the same row count ``m`` and the same image chunking as
upstream (the upstream budget of ``1 << 27`` elements decides the chunks, whatever the free memory is). Everything
after it (threshold, crop, areas, intersections, IoU division) works on exact integers or follows upstream's order.
The memory tier below only sizes counting workspaces (index buffers, row-block products), never the logit product.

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

# sha256 prefixes of the sources this patch was written for (identical in Ultralytics 8.4.220 and 8.4.222)
_EXPECTED = {
    "SegTaskAlignedAssigner.pair_overlaps": "ac67ed1f75a53c88",
    "TaskAlignedAssigner.pair_overlaps": "7fb4d060c75a684f",
}
_UPSTREAM_BITS = 27  # upstream's chunk budget: 1 << 27 mask pixels per matrix product
_I32_MAX = 2**31 - 1  # index values must stay below this (minus one grid) to use int32 index tensors
_state = {"orig": None}
_DENSE_PX = 1 << 25  # route rule: dense iff K * npx <= _DENSE_PX + 4 * window pixels (tests override it)
_GRID_MAX = 1 << 24  # grid pixels: every count, area and their FP32 conversions stay exact
_ORIGINAL = _tal.SegTaskAlignedAssigner.pair_overlaps  # fallback outside the supported domain


def _supported(proto, pd_bboxes, mask_scale):
    """True if this call is inside the domain where the fast routes are proven bit-identical (no device sync)."""
    mh, mw = proto.shape[-2:]
    if mh * mw > _GRID_MAX:
        return False
    bdt = pd_bboxes.dtype  # upstream stores the scaled crop boxes in this dtype and builds coordinates in it
    if torch.promote_types(bdt, mask_scale.dtype) != bdt:  # upstream's box scatter raises here; let it
        return False
    if not bdt.is_floating_point or max(mh, mw) > round(2 / torch.finfo(bdt).eps):
        return False
    dt = proto.device.type
    if dt != "cuda":
        try:
            if torch.is_autocast_enabled(dt):
                return False
        except (TypeError, RuntimeError):  # older torch: query by device type unsupported; check CPU autocast only
            if dt == "cpu" and torch.is_autocast_cpu_enabled():
                return False
    return True


def _runs(cum, a, b, cap):
    """Yield runs (a, e) of items [a, b) of <= `cap` elements (or one larger item); cum: cumulative sizes, 0 first."""
    while a < b:
        e = min(max(int(np.searchsorted(cum, cum[a] + cap, "right")) - 1, a + 1), b)
        if cum[e] > cum[a]:
            yield a, e
        a = e


def _digest(fn):
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]


def pair_overlaps(self, indices, gt_bboxes, pd_bboxes, scores, labels, pd_coef, mask_scale, proto, gt_masks):
    """Return (IoU + mask IoU) / 2 per pair; mask IoU only for each gt's 3 * topk best box-metric pairs, else 0."""
    if not _supported(proto, pd_bboxes, mask_scale):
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
        # scaled boxes rounded to pd_bboxes.dtype, as upstream's scatter into its box buffer does
        c = (pd_bboxes[ub, ua] * mask_scale[ub]).to(pd_bboxes.dtype).ceil().clamp(min=0)
        c = torch.minimum(c, pd_bboxes.new_tensor([mw, mh] * 2))
        wd, ht = (c[:, 2:] - c[:, :2]).nan_to_num().clamp(min=0).long().unbind(1)  # kept columns / rows of the box
        g0 = c[:, 1].nan_to_num().long() * mw + c[:, 0].nan_to_num().long()  # first kept pixel
        work = (wd * ht).sum() + (wd * ht)[inv].sum()  # window pixels to gather
        r, counts = order.argsort()[ub], torch.cat([n[order], work[None]]).tolist()  # one host transfer
        work = counts.pop()
        coef = pd_coef.new_zeros(self.bs, counts[0], pd_coef.shape[-1])
        row = (r * counts[0] + slot)[:, None]
        coef.view(-1, coef.shape[-1]).scatter_(0, row.expand(-1, coef.shape[-1]), pd_coef[ub, ua])
        K, N, npx, dev, gm = len(key), len(sel), mh * mw, coef.device, gt_masks.reshape(-1)
        # Memory tier: sizes counting workspaces only. The logit-product chunks below never depend on it.
        free = torch.cuda.mem_get_info(dev)[0] // 2 - (32 << 20) if coef.is_cuda else 1 << 27
        bits, i, chunks = min(27, max(23, (max(free, 0) // 4).bit_length() - 1)), 0, []
        # Upstream's chunks: images in rank order, (1 << 27) // (m * npx) per chunk, m = anchor count of the first one
        while i < self.bs and counts[i]:
            chunks.append((i, min(self.bs, i + max(1, (1 << _UPSTREAM_BITS) // (counts[i] * npx)))))
            i = chunks[-1][1]
        if K * npx <= _DENSE_PX + 4 * work:  # little to skip: the dense decode is faster and gives the same bits
            boxes = pd_bboxes.new_zeros(self.bs, counts[0], 4)
            boxes.view(-1, 4).scatter_(0, row.expand(-1, 4), pd_bboxes[ub, ua] * mask_scale[ub])
            dtype = torch.half if proto.device.type == "cuda" else torch.float
            ious = iou.new_zeros(self.bs, gt_masks.shape[1], counts[0])  # gt_masks may exceed n_max_boxes
            for lo, hi in chunks:
                m, s = counts[lo], slice(lo, hi)
                o = order[s]
                # the only floating-point step: same operands and shape as upstream
                L = coef[s, :m] @ proto[o].flatten(2)
                if L.dtype == torch.half and m * npx >= 1 << 20 and mw <= 2048 and npx < 1 << 24:
                    # Row blocks (FP16 logits only; with FP32 logits the plain dense code below is faster): threshold
                    # and column crop in one in-place pass; the row crop is applied to the exact per-row intersection
                    # counts; a ones row in place of a ground truth gives the cropped area.
                    C, G = hi - lo, gt_masks.shape[1]
                    x1, y1, x2, y2 = boxes[s, :m].unbind(-1)
                    cx = torch.arange(mw, device=dev, dtype=x1.dtype)  # as upstream crop_mask builds them
                    cy = torch.arange(mh, device=dev, dtype=x1.dtype)
                    colthr = torch.where((cx >= x1[..., None]) & (cx < x2[..., None]), 0.0, float("inf")).to(L.dtype)
                    rows = ((cy >= y1[..., None]) & (cy < y2[..., None])).to(L.dtype).transpose(1, 2)[:, :, None]
                    pm = L.view(C, m, mh, mw).gt_(colthr[:, :, None])  # 0/1 in L's dtype, outside-box columns cleared
                    acc, garea = L.new_zeros(C, G + 1, m, dtype=torch.float), L.new_empty(C, G, dtype=torch.float)
                    step = max(1, (1 << (bits - 3)) // ((G + 1) * m))  # grid rows per product: bounds the row table
                    with autocast(False):  # counts <= mw <= 2048 are exact in FP16; sums over rows are exact in FP32
                        for j in range(C):
                            gj = L.new_empty(G + 1, mh, mw)
                            gj[:G], gj[G] = gt_masks[o[j]], 1
                            garea[j] = gj[:G].flatten(1).sum(-1, dtype=torch.float)
                            for r0 in range(0, mh, step):
                                t = torch.bmm(
                                    gj[:, r0 : r0 + step].transpose(0, 1), pm[j, :, r0 : r0 + step].permute(1, 2, 0)
                                )
                                acc[j] += t.mul_(rows[j, r0 : r0 + step]).sum(0, dtype=torch.float)
                    inter = acc[:, :G]
                    ious[s, :, :m] = inter / (garea[..., None] + acc[:, G:] - inter).clamp(min=1)
                    continue
                pm = L > 0
                del L  # free the logits before the crop (keeps peak memory at the 824b0e7 level)
                pm = crop_mask(pm.view(-1, mh, mw), boxes[s, :m].reshape(-1, 4)).view(pm.shape)
                gmc, pmt = gt_masks[o].flatten(2).to(dtype), pm.to(dtype).transpose(1, 2)
                with autocast(False):  # intersections over <=2048-pixel blocks are exact FP16 integers, unlike BF16
                    inter = sum((gmc[..., k : k + 2048] @ pmt[:, k : k + 2048]).float() for k in range(0, npx, 2048))
                # #27435's FP32 area: exact, since npx <= 2**24 keeps every partial sum an exact integer
                union = gmc.sum(-1, dtype=torch.float)[..., None] + pmt.sum(1, dtype=torch.float)[:, None] - inter
                ious[s, :, :m] = inter / union.clamp(min=1)
            miou.scatter_(0, sel, ious[r[inv], g[sel], slot[inv]])
        else:  # gather only the pixels inside each anchor's box, row by row (same matmul logits)
            first, size = [0] * self.bs, [0] * self.bs  # per image rank: its chunk's first rank and anchor count
            for lo, hi in chunks:
                first[lo:hi], size[lo:hi] = [lo] * (hi - lo), [counts[lo]] * (hi - lo)
            first, size = torch.tensor([first, size], device=dev)
            cnt = n[order]
            pos = (cnt.cumsum(0) - cnt)[r] + slot  # anchor row in image-rank order
            ls, gs, wd, ht = torch.empty(4, K, dtype=torch.long, device=dev).index_copy_(
                1, pos, torch.stack([((r - first[r]) * size[r] + slot) * npx + g0, g0, wd, ht])
            )  # logit start, grid start, width, height, sorted by `pos`
            pa = pos[inv]
            pp = pa.argsort()
            pa = pa[pp]
            gi = (order[r[inv]] * gt_masks.shape[1] + g[sel])[pp]  # gt_masks may exceed n_max_boxes
            wp, hp = wd[pa], ht[pa]
            cum = [
                np.cumsum([0, *v])
                for v in np.split(torch.cat([wd * ht, wp * hp, ht, hp]).cpu().numpy(), [K, K + N, 2 * K + N])
            ]
            (cA, cP, rA, rP), (cAd, cPd, rAd, rPd), cap = (
                cum,
                [torch.as_tensor(v, device=dev) for v in cum],
                1 << (bits - 4),
            )
            ra = torch.repeat_interleave(torch.arange(K, device=dev), ht, output_size=int(rA[-1]))
            j = torch.arange(len(ra), device=dev) - rAd[:-1][ra]  # row within its window
            base = ls[ra] + j * mw - cAd[:-1][ra] - j * wd[ra]  # logit index of a row start minus its element index
            rp = torch.repeat_interleave(torch.arange(N, device=dev), hp, output_size=int(rP[-1]))
            j = torch.arange(len(rp), device=dev) - rPd[:-1][rp]
            gbase = gi[rp] * npx + gs[pa][rp] + j * mw - cPd[:-1][rp] - j * wp[rp]  # same for the gt mask, per pair
            win, apx = (
                torch.empty(int(cA[-1]), dtype=torch.bool, device=dev),
                torch.zeros(K, device=dev, dtype=torch.float),
            )
            offs = np.cumsum([0, *counts])
            # int32 indices when every flat index (and its running offsets) fits, else int64
            lmax, lim = max(counts[lo] * (hi - lo) * npx for lo, hi in chunks), _I32_MAX - npx
            iA = torch.int32 if max(lmax, int(cA[-1])) < lim else torch.long
            iP = torch.int32 if max(gt_masks.numel(), int(cA[-1]), int(cP[-1])) < lim else torch.long
            base, gbase = base.to(iA), gbase.to(iP)
            for lo, hi in chunks:
                L = (coef[lo:hi, : counts[lo]] @ proto[order[lo:hi]].flatten(2)).view(-1)  # logits of images lo..hi
                for a0, a1 in _runs(cA, offs[lo], offs[hi], cap):
                    (e0, e1), (r0, r1) = cA[[a0, a1]], rA[[a0, a1]]
                    idx = torch.repeat_interleave(base[r0:r1], wd[ra[r0:r1]], output_size=e1 - e0)
                    idx.add_(torch.arange(e0, e1, device=dev, dtype=iA))
                    win[e0:e1] = v = L.index_select(0, idx) > 0
                    # a run holds <= max(cap, its largest window <= 2**24) pixels: exact int32 sums
                    cs = torch.zeros(e1 - e0 + 1, dtype=torch.int32, device=dev)
                    cs[1:] = v.cumsum(0, dtype=torch.int32)
                    apx[a0:a1] = (cs[cAd[a0 + 1 : a1 + 1] - e0] - cs[cAd[a0:a1] - e0]).float()
            inter = apx.new_zeros(N)
            for a0, a1 in _runs(cP, 0, N, cap):
                (e0, e1), (r0, r1) = cP[[a0, a1]], rP[[a0, a1]]
                x = torch.arange(e0, e1, device=dev, dtype=iP)
                hit = (
                    gm.index_select(
                        0, torch.repeat_interleave(gbase[r0:r1], wp[rp[r0:r1]], output_size=e1 - e0).add_(x)
                    )
                    != 0
                )
                off = (cAd[:-1][pa[a0:a1]] - cPd[a0:a1]).to(iP)
                hit &= win.index_select(
                    0, torch.repeat_interleave(off, wp[a0:a1] * hp[a0:a1], output_size=e1 - e0).add_(x)
                )
                cs = torch.zeros(e1 - e0 + 1, dtype=torch.int32, device=dev)
                cs[1:] = hit.cumsum(0, dtype=torch.int32)
                inter[a0:a1] = (cs[cPd[a0 + 1 : a1 + 1] - e0] - cs[cPd[a0:a1] - e0]).float()
            gu, gv = gi.unique(return_inverse=True)
            garea = torch.cat(
                [gt_masks.reshape(-1, npx)[x].sum(-1, dtype=torch.float) for x in gu.split(max(1, (1 << bits) // npx))]
            )[gv]
            miou[sel[pp]] = (inter / (garea + apx[pa] - inter).clamp(min=1)).to(miou.dtype)  # upstream casts on store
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
    if found != _EXPECTED:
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
