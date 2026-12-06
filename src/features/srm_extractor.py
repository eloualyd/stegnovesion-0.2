import io
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve

try:
    import jpeglib
    HAS_JPEGLIB = True
except ImportError:
    HAS_JPEGLIB = False

FEATURE_VERSION = "v5_color_srm_minmax"

SRM_KERNEL_SPECS = [
    (np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, -1, 3, -3, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32), (2.0, 4.0)),
    (np.array([[0, 0, 0, 0, 0], [0, 0, -1, 0, 0], [0, 0, 3, 0, 0], [0, 0, -3, 0, 0], [0, 0, 1, 0, 0]], dtype=np.float32), (2.0, 4.0)),
    (np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32), (2.0, 4.0)),
    (np.array([[-1, 2, -1], [2, -4, 2], [0, 0, 0]], dtype=np.float32), (2.0, 4.0)),
    (np.array([[0, 0, 0], [2, -4, 2], [-1, 2, -1]], dtype=np.float32), (2.0, 4.0)),
    (np.array([[-1, 2, 0], [2, -4, 0], [-1, 2, 0]], dtype=np.float32), (2.0, 4.0)),
    (np.array([[0, 2, -1], [0, -4, 2], [0, 2, -1]], dtype=np.float32), (2.0, 4.0)),
    (np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ], dtype=np.float32), (4.0, 8.0)),
]

COLOR_DIFF_KERNELS = [
    (np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=np.float32), 1.0),
    (np.array([[0, 0, 0], [0, -1, 0], [0, 1, 0]], dtype=np.float32), 1.0),
    (np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=np.float32), 2.0),
    (np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=np.float32), 2.0),
    (np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32), 3.0),
]

CALIB_KERNELS = [
    (np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, -1, 3, -3, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32), 2.0),
    (np.array([[0, 0, 0, 0, 0], [0, 0, -1, 0, 0], [0, 0, 3, 0, 0], [0, 0, -3, 0, 0], [0, 0, 1, 0, 0]], dtype=np.float32), 2.0),
    (np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32), 2.0),
    (np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ], dtype=np.float32), 4.0),
]


def _cooccurrence_2d(quantized: np.ndarray, t: int = 2) -> np.ndarray:
    k = 2 * t + 1
    q = np.clip(quantized, -t, t) + t
    h_idx = q[:, :-1].ravel() * k + q[:, 1:].ravel()
    v_idx = q[:-1, :].ravel() * k + q[1:, :].ravel()
    h_hist = np.bincount(h_idx, minlength=k * k).astype(np.float32)
    v_hist = np.bincount(v_idx, minlength=k * k).astype(np.float32)
    h_hist /= h_hist.sum() + 1e-9
    v_hist /= v_hist.sum() + 1e-9
    return np.concatenate([(h_hist + v_hist) * 0.5, np.abs(h_hist - v_hist)])


def _cooccurrence_3tap(quantized: np.ndarray, t: int = 1) -> np.ndarray:
    """3-pixel horizontal & vertical co-occurrence (27 bins) for high-order residual structure."""
    k = 2 * t + 1
    q = np.clip(quantized, -t, t) + t
    h_idx = (q[:, :-2].ravel() * k + q[:, 1:-1].ravel()) * k + q[:, 2:].ravel()
    v_idx = (q[:-2, :].ravel() * k + q[1:-1, :].ravel()) * k + q[2:, :].ravel()
    h_hist = np.bincount(h_idx, minlength=k ** 3).astype(np.float32)
    v_hist = np.bincount(v_idx, minlength=k ** 3).astype(np.float32)
    h_hist /= h_hist.sum() + 1e-9
    v_hist /= v_hist.sum() + 1e-9
    return 0.5 * (h_hist + v_hist)


def _per_channel_srm_features(rgb_u8: np.ndarray) -> np.ndarray:
    rgb_f = rgb_u8.astype(np.float32)
    ch_feats = []
    for c in range(3):
        plane = rgb_f[..., c]
        f_c = []
        for kernel, q_steps in SRM_KERNEL_SPECS:
            res = convolve(plane, kernel, mode="reflect")
            for idx, q_step in enumerate(q_steps):
                q = np.round(res / q_step).astype(np.int32)
                cooc = _cooccurrence_2d(q, t=2)
                f_c.append(cooc[:25])
                f_c.append(cooc[25::5])
                if idx == 0:
                    f_c.append(_cooccurrence_3tap(q, t=1))
        ch_feats.append(np.concatenate(f_c))

    stacked = np.stack(ch_feats, axis=0)
    return np.concatenate([stacked.mean(axis=0), stacked.std(axis=0)])


def _color_diff_and_minmax_srm(rgb_u8: np.ndarray) -> np.ndarray:
    """Color-SRM (R-G, G-B, R-B) + directional minmax residuals to cancel scene edges."""
    rgb_f = rgb_u8.astype(np.float32)
    diffs = [
        rgb_f[..., 0] - rgb_f[..., 1],
        rgb_f[..., 1] - rgb_f[..., 2],
        rgb_f[..., 0] - rgb_f[..., 2],
    ]

    pair_vecs = []
    for d_plane in diffs:
        f_d = []
        for kernel, q_step in COLOR_DIFF_KERNELS:
            res = convolve(d_plane, kernel, mode="reflect")
            q = np.round(res / q_step).astype(np.int32)
            cooc = _cooccurrence_2d(q, t=2)
            f_d.append(cooc[:25])
            f_d.append(_cooccurrence_3tap(q, t=1))
        pair_vecs.append(np.concatenate(f_d))

    stacked_diff = np.stack(pair_vecs, axis=0)

    # Directional minmax along smoother axis (1st & 2nd order) per RGB plane
    mm_vecs = []
    for c in range(3):
        p = rgb_f[..., c]
        rh1 = p[1:-1, 2:] - p[1:-1, 1:-1]
        rv1 = p[2:, 1:-1] - p[1:-1, 1:-1]
        smin1 = np.where(np.abs(rh1) <= np.abs(rv1), rh1, rv1)
        smax1 = np.where(np.abs(rh1) > np.abs(rv1), rh1, rv1)

        rh2 = p[1:-1, :-2] - 2.0 * p[1:-1, 1:-1] + p[1:-1, 2:]
        rv2 = p[:-2, 1:-1] - 2.0 * p[1:-1, 1:-1] + p[2:, 1:-1]
        smin2 = np.where(np.abs(rh2) <= np.abs(rv2), rh2, rv2)
        smax2 = np.where(np.abs(rh2) > np.abs(rv2), rh2, rv2)

        f_m = []
        for arr, qs in ((smin1, 1.0), (smax1, 2.0), (smin2, 2.0), (smax2, 4.0)):
            q = np.round(arr / qs).astype(np.int32)
            f_m.append(_cooccurrence_2d(q, t=2)[:25])
            f_m.append(_cooccurrence_3tap(q, t=1))
        mm_vecs.append(np.concatenate(f_m))

    stacked_mm = np.stack(mm_vecs, axis=0)
    return np.concatenate([
        stacked_diff.mean(axis=0),
        stacked_diff.std(axis=0),
        stacked_mm.mean(axis=0),
    ])


def _simulate_lsbm_calibration(rgb_u8: np.ndarray, rate: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(1337)
    out = rgb_u8.astype(np.int16)
    mask = rng.random(out.shape) < rate
    target = rng.integers(0, 2, size=out.shape, dtype=np.int16)
    mismatch = mask & ((out & 1) != target)
    step = rng.choice(np.array([-1, 1], dtype=np.int16), size=out.shape)
    step[out == 0] = 1
    step[out == 255] = -1
    out[mismatch] += step[mismatch]
    return np.clip(out, 0, 255).astype(np.uint8)


def _hcf_com(channel_u8: np.ndarray) -> float:
    hist = np.bincount(channel_u8.ravel(), minlength=256).astype(np.float64)
    mag = np.abs(np.fft.rfft(hist))[1:128]
    freqs = np.arange(1, 128, dtype=np.float64)
    return float(np.sum(freqs * mag) / (np.sum(mag) + 1e-9))


def _region_calib_stats(
    rgb_u8: np.ndarray,
    smooth_masks: list[np.ndarray],
    edge_masks: list[np.ndarray],
) -> np.ndarray:
    ch_vecs = []
    for c in range(3):
        ch = rgb_u8[..., c]
        plane = ch.astype(np.float32)
        sm = smooth_masks[c]
        em = edge_masks[c]

        feats = []
        for kernel, q_step in CALIB_KERNELS:
            res = convolve(plane, kernel, mode="reflect")
            q = np.clip(np.round(res / q_step).astype(np.int32), -2, 2) + 2
            hs = np.bincount(q[sm], minlength=5).astype(np.float32)
            he = np.bincount(q[em], minlength=5).astype(np.float32)
            hs /= hs.sum() + 1e-9
            he /= he.sum() + 1e-9
            feats.extend(hs.tolist())
            feats.extend(he.tolist())

        b0 = (ch & 1).astype(np.float32)
        b1 = ((ch >> 1) & 1).astype(np.float32)
        h_diff0 = (b0[:, :-1] != b0[:, 1:]).astype(np.float32)
        v_diff0 = (b0[:-1, :] != b0[1:, :]).astype(np.float32)
        h_diff1 = (b1[:, :-1] != b1[:, 1:]).astype(np.float32)

        sm_h, em_h = sm[:, :-1], em[:, :-1]
        sm_v, em_v = sm[:-1, :], em[:-1, :]

        t0_sm = 0.5 * (float(h_diff0[sm_h].mean()) + float(v_diff0[sm_v].mean()))
        t0_em = 0.5 * (float(h_diff0[em_h].mean()) + float(v_diff0[em_v].mean()))
        t1_sm = float(h_diff1[sm_h].mean())
        t1_em = float(h_diff1[em_h].mean())

        com = _hcf_com(ch)
        feats.extend([t0_sm, t0_em, t0_sm - t1_sm, t0_em - t1_em, com])
        ch_vecs.append(np.asarray(feats, dtype=np.float32))

    stacked = np.stack(ch_vecs, axis=0)
    return np.concatenate([stacked.mean(axis=0), stacked.std(axis=0)])


def _spatial_self_calib_features(rgb_u8: np.ndarray) -> np.ndarray:
    smooth_masks, edge_masks = [], []
    for c in range(3):
        upper = (rgb_u8[..., c] & 0xFE).astype(np.float32)
        act = np.zeros_like(upper)
        act[:-1, :-1] = np.abs(upper[:-1, :-1] - upper[:-1, 1:]) + np.abs(upper[:-1, :-1] - upper[1:, :-1])
        med = float(np.median(act))
        sm = act <= med
        if sm.all() or (~sm).all():
            sm = np.zeros_like(upper, dtype=bool)
            sm[::2, :] = True
        smooth_masks.append(sm)
        edge_masks.append(~sm)

    rgb_cal = _simulate_lsbm_calibration(rgb_u8, rate=0.5)
    raw_stats = _region_calib_stats(rgb_u8, smooth_masks, edge_masks)
    cal_stats = _region_calib_stats(rgb_cal, smooth_masks, edge_masks)
    diff_stats = raw_stats - cal_stats
    return np.concatenate([diff_stats, raw_stats])


def _rs_counts(channel_u8: np.ndarray) -> tuple[float, float, float, float]:
    h, w = channel_u8.shape
    w4 = (w // 4) * 4
    g = channel_u8[:, :w4].reshape(-1, 4).astype(np.int16)
    base_var = np.abs(g[:, 1] - g[:, 0]) + np.abs(g[:, 2] - g[:, 1]) + np.abs(g[:, 3] - g[:, 2])

    gp = g.copy()
    gp[:, 1] ^= 1
    gp[:, 2] ^= 1
    var_p = np.abs(gp[:, 1] - gp[:, 0]) + np.abs(gp[:, 2] - gp[:, 1]) + np.abs(gp[:, 3] - gp[:, 2])

    gn = g.copy()
    gn[:, 1] = ((gn[:, 1] + 1) ^ 1) - 1
    gn[:, 2] = ((gn[:, 2] + 1) ^ 1) - 1
    var_n = np.abs(gn[:, 1] - gn[:, 0]) + np.abs(gn[:, 2] - gn[:, 1]) + np.abs(gn[:, 3] - gn[:, 2])

    n = float(len(g)) + 1e-9
    rm = float(np.sum(var_p > base_var)) / n
    sm = float(np.sum(var_p < base_var)) / n
    r_m = float(np.sum(var_n > base_var)) / n
    s_m = float(np.sum(var_n < base_var)) / n
    return rm, sm, r_m, s_m


def _rs_estimate_rate(channel_u8: np.ndarray) -> list[float]:
    rm0, sm0, r_m0, s_m0 = _rs_counts(channel_u8)
    rm1, sm1, r_m1, s_m1 = _rs_counts(channel_u8 ^ 1)

    d0 = rm0 - sm0
    d_0 = r_m0 - s_m0
    d1 = rm1 - sm1
    d_1 = r_m1 - s_m1

    a = 2.0 * (d1 + d0)
    b = d_0 - d_1 - d1 - 3.0 * d0
    c = d0 - d_0
    disc = b * b - 4.0 * a * c
    p_est = 0.0
    if disc >= 0.0 and abs(a) > 1e-9:
        sq = np.sqrt(disc)
        z1 = (-b + sq) / (2.0 * a)
        z2 = (-b - sq) / (2.0 * a)
        z = z1 if abs(z1) < abs(z2) else z2
        if abs(z - 0.5) > 1e-6:
            p_est = float(np.clip(z / (z - 0.5), -0.2, 1.2))

    return [p_est, rm0 - r_m0, sm0 - s_m0, rm1 - r_m1, sm1 - s_m1]


def _spatial_forensic_features(rgb_u8: np.ndarray) -> np.ndarray:
    feats = []
    lsbs = []
    res_planes = []

    for c in range(3):
        ch = rgb_u8[..., c]
        feats.extend(_rs_estimate_rate(ch))

        hist = np.bincount(ch.ravel(), minlength=256).astype(np.float64)
        even, odd = hist[0::2], hist[1::2]
        exp = 0.5 * (even + odd)
        mask = exp > 10.0
        chi2 = float(np.mean(((even[mask] - exp[mask]) ** 2) / exp[mask])) if mask.any() else 0.0
        pov_rel = float(np.mean(np.abs(even - odd) / (even + odd + 1.0)))

        com_full = _hcf_com(ch)
        h2, w2 = (ch.shape[0] // 2) * 2, (ch.shape[1] // 2) * 2
        down = (ch[:h2:2, :w2:2].astype(np.uint16) + ch[1:h2:2, 1:w2:2].astype(np.uint16)) // 2
        com_down = _hcf_com(down.astype(np.uint8))
        com_ratio = com_full / (com_down + 1e-6)

        b0 = (ch & 1).astype(np.float32)
        b1 = ((ch >> 1) & 1).astype(np.float32)
        b2 = ((ch >> 2) & 1).astype(np.float32)
        t0 = float(np.mean(b0[:, :-1] != b0[:, 1:]) + np.mean(b0[:-1, :] != b0[1:, :])) * 0.5
        t1 = float(np.mean(b1[:, :-1] != b1[:, 1:]) + np.mean(b1[:-1, :] != b1[1:, :])) * 0.5
        t2 = float(np.mean(b2[:, :-1] != b2[:, 1:]) + np.mean(b2[:-1, :] != b2[1:, :])) * 0.5

        feats.extend([chi2, pov_rel, com_ratio, t0, t0 - t1, t0 - t2, float(b0.mean())])
        lsbs.append(b0.ravel())
        ch_f = ch.astype(np.float32)
        res_planes.append((ch_f[:, 1:] - ch_f[:, :-1]).ravel())

    for i, j in ((0, 1), (1, 2), (0, 2)):
        c_lsb = float(np.corrcoef(lsbs[i], lsbs[j])[0, 1])
        c_res = float(np.corrcoef(res_planes[i], res_planes[j])[0, 1])
        feats.append(0.0 if np.isnan(c_lsb) else c_lsb)
        feats.append(0.0 if np.isnan(c_res) else c_res)

    return np.asarray(feats, dtype=np.float32)


def _dct_plane_stats(dct_blocks: np.ndarray) -> np.ndarray:
    ac = dct_blocks.reshape(dct_blocks.shape[0], dct_blocks.shape[1], 64)[:, :, 1:]
    ac_clip = np.clip(ac, -3, 3) + 3

    a1 = ac_clip[:, :, :-1].ravel()
    a2 = ac_clip[:, :, 1:].ravel()
    intra_hist = np.bincount(a1 * 7 + a2, minlength=49).astype(np.float32)
    intra_hist /= intra_hist.sum() + 1e-9

    h_idx = ac_clip[:, :-1, :].ravel() * 7 + ac_clip[:, 1:, :].ravel()
    v_idx = ac_clip[:-1, :, :].ravel() * 7 + ac_clip[1:, :, :].ravel()
    inter_h = np.bincount(h_idx, minlength=49).astype(np.float32)
    inter_v = np.bincount(v_idx, minlength=49).astype(np.float32)
    inter_h /= inter_h.sum() + 1e-9
    inter_v /= inter_v.sum() + 1e-9
    inter_hist = 0.5 * (inter_h + inter_v)

    nz = ac != 0
    nz_count = float(np.sum(nz)) + 1e-9
    even_nz = float(np.sum(nz & ((ac & 1) == 0))) / nz_count
    c1 = float(np.sum(np.abs(ac) == 1)) / nz_count
    c2 = float(np.sum(np.abs(ac) == 2)) / nz_count
    c3 = float(np.sum(np.abs(ac) == 3)) / nz_count

    return np.concatenate([
        intra_hist,
        inter_hist,
        np.asarray([even_nz, c1, c2, c3, c1 / (c2 + 1e-6)], dtype=np.float32),
    ])


def _jpeg_calibrated_dct_features(image_path: Path, rgb_u8: np.ndarray) -> np.ndarray:
    if not HAS_JPEGLIB:
        return np.zeros(309, dtype=np.float32)

    try:
        j_sus = jpeglib.read_dct(str(image_path))
    except Exception:
        return np.zeros(309, dtype=np.float32)

    h, w, _ = rgb_u8.shape
    h8 = ((h - 4) // 8) * 8
    w8 = ((w - 4) // 8) * 8
    cropped = Image.fromarray(rgb_u8[4 : 4 + h8, 4 : 4 + w8])
    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=85)
    tmp_bytes = buf.getvalue()

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tf.write(tmp_bytes)
        tmp_path = tf.name
    try:
        j_cal = jpeglib.read_dct(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    sus_y = _dct_plane_stats(j_sus.Y)
    cal_y = _dct_plane_stats(j_cal.Y)
    diff_y = sus_y - cal_y

    if j_sus.Cb is not None and j_cal.Cb is not None:
        sus_c = 0.5 * (_dct_plane_stats(j_sus.Cb) + _dct_plane_stats(j_sus.Cr))
        cal_c = 0.5 * (_dct_plane_stats(j_cal.Cb) + _dct_plane_stats(j_cal.Cr))
        diff_c = sus_c - cal_c
    else:
        diff_c = np.zeros_like(diff_y)

    return np.concatenate([sus_y, diff_y, diff_c])


def extract_features(image_path: str | Path, max_side: int = 512) -> np.ndarray:
    """Extract Color-SRM + MinMax SRM + Spatial Self-Calib + RS/HCF + Calibrated DCT features."""
    p = Path(image_path)
    with Image.open(p) as im:
        fmt = (im.format or "").upper()
        img = im.convert("RGB")

    w, h = img.size
    if w > max_side or h > max_side:
        cw, ch = min(w, max_side), min(h, max_side)
        x0 = ((w - cw) // 2) & ~7
        y0 = ((h - ch) // 2) & ~7
        img = img.crop((x0, y0, x0 + cw, y0 + ch))

    rgb_u8 = np.asarray(img, dtype=np.uint8)
    srm_vec = _per_channel_srm_features(rgb_u8)
    color_mm_vec = _color_diff_and_minmax_srm(rgb_u8)
    self_calib_vec = _spatial_self_calib_features(rgb_u8)
    spatial_vec = _spatial_forensic_features(rgb_u8)
    jpeg_vec = _jpeg_calibrated_dct_features(p, rgb_u8) if fmt in {"JPEG", "JPG"} else np.zeros(309, dtype=np.float32)

    return np.concatenate([srm_vec, color_mm_vec, self_calib_vec, spatial_vec, jpeg_vec]).astype(np.float32)
