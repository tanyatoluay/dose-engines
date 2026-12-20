"""Dec 15 update meeting, all engines against PortPy (Eclipse AAA) on the same beamlets, the same CT voxels,
the same plan and ONE calibration rule:

  PortPy (Eclipse AAA)     the reference: untruncated inf_matrix_full, upsampled trilinearly from its 2.93 mm dose
                           voxels to each DICOM CT voxel centre by physical position (Dec 8)
  matRad (pyRadPlan)       SVD pencil beam computed directly on the CT voxels, PortPy's beamlets as 2.5 mm rays (Dec 8)
  OpenTPS (CCC, tuned)     collapsed cone computed directly on the CT voxels, one CCC beamlet per PortPy beamlet,
                           beam model tuned to PortPy's open fields (Dec 8, "OpenTPS tuned")
  matRad MC (pyRadMC)      Monte Carlo scored directly on the CT voxels, one aperture per PortPy beamlet (Dec 15)

    python "update meeting/15 Dec/All engines vs PortPy/engines_vs_portpy.py" --patient Lung_Patient_51

All four doses are on the same 1,724,861 DICOM CT voxels (0.98 x 0.98 x 3 mm) inside PortPy's calculation box.
Calibration, the same for every engine (Dec 8's rule): every beamlet at weight 1 (open fields), the engine's dose
kept only where PortPy's beam has dose, summed over the beams; k = least-squares factor engine -> PortPy over the
voxels where PortPy's summed open field exceeds 20 % of its maximum. The plan dose of each engine is then
k x (its plan dose, same support) / k_pyRadPlan x fractions, exactly like PortPy's own plan dose. One global factor
per engine, no per-beam or per-tissue factor. Organs judged as on Dec 1 and Dec 8: +-1 Gy on parallel = mean,
serial = Dmax (D5 % shown too), target = D95. 10 repetitions x 10 random slices, seed 20261201. Research use only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

SEED = 20261201
N_REPS, N_SLICES = 10, 10
TOL_GY = 1.0
BLOCK = 3
ORGANS = ["PTV", "GTV", "CORD", "ESOPHAGUS", "HEART", "LUNG_L", "LUNG_R", "LUNGS_NOT_GTV"]
LABEL = {"PTV": "PTV", "GTV": "GTV", "CORD": "Spinal cord", "ESOPHAGUS": "Oesophagus", "HEART": "Heart",
         "LUNG_L": "Lung L", "LUNG_R": "Lung R", "LUNGS_NOT_GTV": "Lungs - GTV"}
CODE = {"PTV": "P", "GTV": "G", "CORD": "C", "ESOPHAGUS": "E", "HEART": "H", "LUNG_L": "L", "LUNG_R": "L"}
CLINICAL = {
    "PTV": ("target", "D95", "coverage: dose received by 95 % of the volume"),
    "GTV": ("target", "D95", "coverage: dose received by 95 % of the volume"),
    "CORD": ("serial", "Dmax", "serial organ: one overdosed segment can cause damage, so the maximum counts"),
    "ESOPHAGUS": ("serial", "Dmax", "serial organ: the maximum counts"),
    "HEART": ("parallel", "mean", "parallel organ: damage depends on the volume irradiated, so the mean counts"),
    "LUNG_L": ("parallel", "mean", "parallel organ: the mean counts"),
    "LUNG_R": ("parallel", "mean", "parallel organ: the mean counts"),
    "LUNGS_NOT_GTV": ("parallel", "mean", "parallel organ (both lungs minus GTV): the mean counts"),
}
REF_LABEL = "PortPy (Eclipse AAA)"
ENG = ["pb", "ot", "mc"]
ENG_LABEL = {"pb": "matRad (pyRadPlan)", "ot": "OpenTPS (CCC, tuned)", "mc": "matRad MC (pyRadMC)"}
SHORT = {"pb": "matRad", "ot": "OpenTPS", "mc": "matRad MC"}
COLOR = {"pb": "#e07b39", "ot": "#1baf7a", "mc": "#2a6fdb"}



# ----------------------------------------------------------------------------- metrics
def dvh_metrics(v: np.ndarray) -> dict:
    if len(v) == 0:
        return {m: np.nan for m in ("mean", "Dmax", "D5", "D95")}
    s = np.sort(v)[::-1]
    q = lambda p: float(s[min(len(s) - 1, int(np.ceil(p / 100 * len(s))) - 1)])  # noqa: E731
    return {"mean": float(s.mean()), "Dmax": float(s[0]), "D5": q(5), "D95": q(95)}


def gamma2d(ref, ev, spacing_yx, norm_gy, dd=0.03, dta=3.0, cutoff_gy=None):
    """Global 2D gamma on one slice: dd x norm_gy, dta mm, points with ref > cutoff_gy (as on Dec 8)."""
    cutoff_gy = 0.1 * norm_gy if cutoff_gy is None else cutoff_gy
    pts = np.argwhere(ref > cutoff_gy)
    if not len(pts):
        return np.nan, 0
    rv = ref[tuple(pts.T)]
    r = np.arange(-dta, dta + 1e-6, 0.5)
    best = np.full(len(pts), np.inf)
    for a in r:
        for b in r:
            if a * a + b * b > dta * dta:
                continue
            e = map_coordinates(ev, (pts + np.array([a, b]) / spacing_yx).T, order=1, mode="nearest")
            best = np.minimum(best, ((e - rv) / (dd * norm_gy)) ** 2 + (a * a + b * b) / dta ** 2)
    return float((best <= 1).mean()), int(len(pts))


def gamma3d(ref, ev, spacing_zyx, dd=0.03, dta_mm=3.0, cutoff=0.10, step_mm=1.0, mask=None):
    from scipy.ndimage import map_coordinates as mc_
    dmax = float(ref.max())
    sel_ = ref > cutoff * dmax
    if mask is not None:
        sel_ &= mask
    pts = np.argwhere(sel_)
    rv = ref[tuple(pts.T)]
    sp_ = np.asarray(spacing_zyx, float)
    r = np.arange(-dta_mm, dta_mm + 1e-6, step_mm)
    best = np.full(len(pts), np.inf)
    for s1 in [(a_, b_, c_) for a_ in r for b_ in r for c_ in r if a_ * a_ + b_ * b_ + c_ * c_ <= dta_mm ** 2]:
        s1 = np.array(s1)
        e = mc_(ev, (pts + s1 / sp_).T, order=1, mode="nearest")
        best = np.minimum(best, ((e - rv) / (dd * dmax)) ** 2 + (s1 ** 2).sum() / dta_mm ** 2)
    return float((best <= 1.0).mean()), int(len(pts))


def fluences(d):
    """Per beam: the plan's weights on PortPy's beamlets (2.5 x 5 mm), as a beam's-eye-view grid relative
    to the beam maximum. All three engines receive exactly these weights."""
    tab, w = d["beams"]["tab"], d["beams"]["w"]
    out = []
    for b, g in enumerate(d["beams"]["gantry"]):
        sel = np.flatnonzero(np.abs(tab[:, 1] - g) < 0.5)
        bx, by, wx, wy = tab[sel, 3], tab[sel, 4], float(tab[sel[0], 5]), float(tab[sel[0], 6])
        xs = np.arange(bx.min(), bx.max() + wx / 2, wx)
        ys = np.arange(by.max(), by.min() - wy / 2, -wy)
        G = np.full((len(ys), len(xs)), np.nan)
        G[np.rint((ys[0] - by) / wy).astype(int), np.rint((bx - xs[0]) / wx).astype(int)] = w[sel] / w[sel].max()
        out.append({"gantry": float(g), "grid": G, "xs": xs, "ys": ys, "n": int(len(sel)), "mu_max": float(w[sel].max()),
                    "wx": wx, "wy": wy})
    return out


def beam_frame(d, b):
    from pyRadPlan.geometry import get_beam_rotation_matrix
    g = float(d["beams"]["gantry"][b])
    R = np.asarray(get_beam_rotation_matrix(g, 0.0), float)
    iso = np.asarray(d["beams"]["iso"][b], float)
    return {"iso": iso, "u": R @ [1.0, 0, 0], "v": R @ [0, 0, 1.0], "src": iso + R @ [0, -1000.0, 0]}


def drr_and_organs(d, b, xs, ys, flip, step_mm=2.0):
    """DRR (water-equivalent path, mm) and projected organ masks on a 1 mm beam's-eye-view grid."""
    bg = beam_frame(d, b)
    o, s, n = d["grid_full"]
    mu = np.clip((d["hu_full"] + 1000.0) / 1000.0, 0, None)
    X, Y = np.meshgrid(np.asarray(xs) * flip[0], np.asarray(ys) * flip[1])
    P = bg["iso"] + X[..., None] * bg["u"] + Y[..., None] * bg["v"]
    dirs = P - bg["src"]
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    img = np.zeros(X.shape)
    for t_ in np.arange(1000 - 350, 1000 + 350, step_mm):
        Q = bg["src"] + t_ * dirs
        idx = [(Q[..., a] - o[a]) / s[a] for a in (2, 1, 0)]
        img += map_coordinates(mu, idx, order=1, mode="constant", cval=0.0) * step_mm
    nrm = bg["iso"] - bg["src"]
    nrm /= np.linalg.norm(nrm)
    org = {}
    from scipy.ndimage import binary_closing, binary_fill_holes
    o, s, n = d["grid"]
    for name in ["PTV", "GTV", "CORD", "ESOPHAGUS", "HEART", "LUNG_L", "LUNG_R"]:
        k, j, i = np.nonzero(d["masks"][name][:, ::2, ::2])
        if not len(k):
            continue
        Q = np.stack([o[0] + 2 * i * s[0], o[1] + 2 * j * s[1], o[2] + k * s[2]], 1)
        dv = Q - bg["src"]
        tt = ((bg["iso"] - bg["src"]) @ nrm) / (dv @ nrm)
        Pp = bg["src"] + tt[:, None] * dv - bg["iso"]
        bx, by = (Pp @ bg["u"]) * flip[0], (Pp @ bg["v"]) * flip[1]
        ci = np.rint((bx - xs[0]) / (xs[1] - xs[0])).astype(int)
        ri = np.rint((by - ys[0]) / (ys[1] - ys[0])).astype(int)
        m = np.zeros((len(ys), len(xs)), bool)
        ok = (ci >= 0) & (ci < len(xs)) & (ri >= 0) & (ri < len(ys))
        m[ri[ok], ci[ok]] = True
        org[name] = binary_fill_holes(binary_closing(m, iterations=4)) if m.any() else m
    return img, org


def dose_bands(d):
    body = d["masks"]["BODY"]
    out = []
    for lo, hi in [(0.5, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 45), (45, 55), (55, 62), (62, 75)]:
        m = body & (d["ecl"] >= lo) & (d["ecl"] < hi)
        r = float(d["ecl"][m].mean()) if m.any() else np.nan
        out.append({"band": f"{lo:g}-{hi:g} Gy", "n": int(m.sum()),
                    **{e: (float(d[e][m].mean() / r) if m.any() else None) for e in ENG}})
    return out


def tissue_ratio(d, e):
    ref, hu = d["ecl"], d["hu"]
    hi = (ref > 0.5 * ref.max()) & d["masks"]["BODY"]
    out = {}
    for name, sel in [("lung", hu < -500), ("soft_tissue", (hu >= -500) & (hu < 300)), ("bone", hu >= 300)]:
        m = hi & sel
        out[name] = round(float(np.mean(d[e][m] / ref[m])), 4) if m.any() else None
    return out


# ----------------------------------------------------------------------------- data and calibration
def ls_fit(ev, ref, frac=0.2):
    """Dec 8's estimator: least-squares factor ev -> ref over voxels where ref > frac x its maximum,
    and the relative RMS that is left there."""
    m = ref > frac * ref.max()
    k = float((ev[m] * ref[m]).sum() / (ev[m] ** 2).sum())
    return k, float(np.sqrt(((k * ev[m] - ref[m]) ** 2).mean()) / ref[m].mean())


def load(a) -> dict:
    import pydicom
    root = Path(a.root)
    base = root / "results" / "ct_grid" / a.patient
    pl = np.load(base / "plan_lattice" / "per_beam.npz")
    plan = json.loads((base / "plan_lattice" / "plan.json").read_text())
    op = np.load(base / "open_fields_lattice" / "open_fields_on_ct_grid.npz")
    ot = np.load(base / "opentps_tuned" / "plan_doses.npz")
    shape = tuple(int(v) for v in pl["ct_shape"])
    sel = pl["ct_voxels"]
    checks = {"voxels_same_in_all_files": bool(np.array_equal(sel, op["ct_voxels"]) and np.array_equal(sel, ot["ct_voxels"])),
              "portpy_open_fields_identical_in_all_files": bool(np.allclose(op["portpy_per_beam"], ot["open_portpy"]))}
    if not all(checks.values()):
        raise RuntimeError(f"inputs do not line up: {checks}")
    nb = len(pl["gantry"])
    k_pp = float(plan["k"])                         # PortPy units per pyRadPlan unit (Dec 8): fixes the Gy scale
    nfx, rx = int(plan["n_fractions"]), float(plan["prescription_gy"] or 60.0)
    mcz = [np.load(base / "plan_mc" / f"beam_{b}.npz") for b in range(nb)]
    O_pp = op["portpy_per_beam"].astype(np.float64)
    S_open = O_pp > 0
    S_plan = pl["portpy_full"] > 0
    k_ot_old = float(ot["k"])
    # raw doses per beam, each in its engine's own units
    raw_open = {"pb": op["pyradplan_raw_per_beam"].astype(np.float64), "ot": ot["open_opentps"].astype(np.float64),
                "mc": np.stack([z["open"] for z in mcz], 1).astype(np.float64)}
    raw_plan = {"pb": pl["pyradplan"].astype(np.float64) / nfx,
                "ot": ot["opentps_per_beam"].astype(np.float64) * k_pp / (k_ot_old * nfx),
                "mc": np.stack([z["plan"] for z in mcz], 1).astype(np.float64)}
    mc_sig = np.stack([z["plan_sigma"] for z in mcz], 1).astype(np.float64)
    ref_open = O_pp.sum(1)
    cal, dose = {}, {}
    previous = {"pb": k_pp, "ot": k_ot_old, "mc": getattr(a, "mc_previous_k", None)}
    previous_rule = {"pb": "least squares, same support (Dec 8)", "ot": "least squares, no support (Dec 8)",
                     "mc": "ratio of sums, no support (first Dec 15 version)" if previous["mc"] else "none (first run)"}
    for e in ENG:
        out_open = float((raw_open[e] * ~S_open).sum() / raw_open[e].sum())
        out_plan = float((raw_plan[e] * ~S_plan).sum() / raw_plan[e].sum())
        k, rms = ls_fit(np.where(S_open, raw_open[e], 0).sum(1), ref_open)
        cal[e] = {"k": k, "previous_k": previous[e], "previous_rule": previous_rule[e],
                  "change_pct": 100 * (k / previous[e] - 1) if previous[e] else None,
                  "open_relative_rms_above_20pct": rms, "open_dose_outside_portpy_support_pct": 100 * out_open,
                  "plan_dose_outside_portpy_support_pct": 100 * out_plan}
        dose[e] = (np.where(S_plan, raw_plan[e], 0) * (k / k_pp * nfx)).sum(1).astype(np.float32)
        if e == "mc":
            sig = np.sqrt((np.where(S_plan, mc_sig, 0) ** 2).sum(1)) * (k / k_pp * nfx)
    zyx = np.array(np.unravel_index(sel, shape))
    lo, hi = zyx.min(1), zyx.max(1) + 1
    bshape = tuple(int(v) for v in hi - lo)
    inner = np.ravel_multi_index(tuple(zyx - lo[:, None]), bshape)

    def vol(v, fill=0.0, dtype=np.float32):
        o = np.full(int(np.prod(bshape)), fill, dtype)
        o[inner] = v
        return o.reshape(bshape)
    ddir = root / "data" / "dicom" / a.patient
    sl = sorted((pydicom.dcmread(f) for f in sorted(ddir.rglob("CT*.dcm"))), key=lambda s_: float(s_.ImagePositionPatient[2]))
    names = [Path(s_.filename).name for s_ in sl]
    hu_full = np.stack([s_.pixel_array * float(s_.RescaleSlope) + float(s_.RescaleIntercept) for s_ in sl]).astype(np.float32)
    origin = np.array([float(v) for v in sl[0].ImagePositionPatient])
    spacing = np.array([float(sl[0].PixelSpacing[1]), float(sl[0].PixelSpacing[0]),
                        float(sl[1].ImagePositionPatient[2]) - float(sl[0].ImagePositionPatient[2])])
    checks["dicom_ct_shape"] = list(hu_full.shape)
    checks["dicom_origin_mm"] = origin.tolist()
    checks["dicom_spacing_mm"] = spacing.tolist()
    checks["grid_matches_plan_files"] = bool(tuple(hu_full.shape) == shape and np.allclose(origin, pl["origin"], atol=0.01)
                                             and np.allclose(spacing, pl["spacing"], atol=0.001))
    if not checks["grid_matches_plan_files"]:
        raise RuntimeError(f"DICOM grid differs from the plan files: {checks}")
    hu = np.ascontiguousarray(hu_full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    o_box = origin + np.array([lo[2], lo[1], lo[0]]) * spacing
    idx = np.arange(len(sel))
    masks = {o: vol(np.isin(idx, pl[f"vox_{o}"]) if f"vox_{o}" in pl.files else np.zeros(len(sel), bool), False, bool)
             for o in ORGANS}
    masks["BODY"] = vol(np.isin(idx, pl["vox_BODY"]), False, bool)
    nb_meta = json.loads((base / "plan_mc" / "meta.json").read_text())
    d = {"patient": a.patient, "grid": (o_box, spacing, bshape), "shape": bshape, "hu": hu,
         "hu_full": hu_full, "grid_full": (origin, spacing, shape),
         "ecl": vol(pl["portpy_full"].sum(1)), "masks": masks, "rx": rx, "nfx": nfx,
         "beams": {"gantry": pl["gantry"], "iso": [np.asarray(nb_meta["iso_mm"])] * nb,
                   "tab": pl["portpy_beamlets"], "w": pl["fluence_portpy"].astype(float)},
         "files": {k: names[lo[0] + k] for k in range(bshape[0])}, "ct_index0": int(lo[0]),
         "calib": cal, "k_pp": k_pp, "checks": checks, "mc_meta": nb_meta, "n_voxels": int(len(sel))}
    for e in ENG:
        d[e] = vol(dose[e])
    sigv = vol(sig)
    m = (d["ecl"] > 0.5 * rx) & masks["BODY"]
    d["noise_pct"] = float(np.median(sigv[m] / np.maximum(d["mc"][m], 1e-6)) * 100)
    return d


# ----------------------------------------------------------------------------- analysis
def organ_table(d, kz_sel):
    out = {}
    for o in ORGANS:
        m = d["masks"][o].copy()
        if kz_sel is not None:
            keep = np.zeros(d["shape"][0], bool)
            keep[kz_sel] = True
            m &= keep[:, None, None]
        ref = dvh_metrics(d["ecl"][m])
        typ, judged, _ = CLINICAL[o]
        row = {"voxels": int(m.sum()), "type": typ, "judged": judged, "ecl": ref}
        for e in ENG:
            v = dvh_metrics(d[e][m])
            diff = v[judged] - ref[judged]
            row[e] = v
            row[f"{e}_diff_gy"] = diff
            row[f"{e}_pass"] = None if np.isnan(diff) else bool(abs(diff) <= TOL_GY)
        out[o] = row
    return out


def run(d):
    ecl, body = d["ecl"], d["masks"]["BODY"]
    kmax = ecl.reshape(d["shape"][0], -1).max(1)
    k_all = np.flatnonzero(kmax > 0.1 * d["rx"])
    rng = np.random.default_rng(SEED)
    reps = [np.sort(rng.choice(k_all, N_SLICES, replace=False)) for _ in range(N_REPS)]
    sp_yx = np.array([d["grid"][1][1], d["grid"][1][0]])
    per_slice = {}
    for k in sorted(set(np.concatenate(reps).tolist())):
        R = np.where(body[k], ecl[k], 0.0)
        hi = (R > 0.1 * d["rx"]) & body[k]
        s = {"z_mm": float(d["grid"][0][2] + k * d["grid"][1][2]), "file": d["files"][k], "ct_index": k + d["ct_index0"],
             "voxels_over_10pct_rx": int(hi.sum()), "ecl_max": float(R[body[k]].max()),
             "organs": [o for o in ORGANS if d["masks"][o][k].any()]}
        for e in ENG:
            E = np.where(body[k], d[e][k], 0.0)
            diff = (E - R)[hi]
            g, n = gamma2d(R, E, sp_yx, d["rx"])
            s.update({f"{e}_max": float(E[body[k]].max()),
                      f"{e}_mean_abs_diff_gy": float(np.abs(diff).mean()) if hi.any() else np.nan,
                      f"{e}_mean_diff_gy": float(diff.mean()) if hi.any() else np.nan,
                      f"{e}_within_1gy_pct": float((np.abs(diff) <= TOL_GY).mean() * 100) if hi.any() else np.nan,
                      f"{e}_gamma_3pct_3mm_pct": g * 100 if n else np.nan})
        per_slice[k] = s
    rep_res = [{"slices": [int(v) for v in r], "organs": organ_table(d, r)} for r in reps]
    whole = organ_table(d, None)
    return reps, per_slice, rep_res, whole


def block_slice(d, k):
    b = BLOCK
    ny, nx = d["shape"][1:]
    cy, cx = ny // b, nx // b

    def blk(img):
        return img[:cy * b, :cx * b].reshape(cy, b, cx, b).mean(axis=(1, 3))
    body = blk(d["masks"]["BODY"][k].astype(float)) >= 0.5
    imgs = {e: np.where(body, blk(d[e][k]), np.nan) for e in ["ecl"] + ENG}
    org = np.full((cy, cx), "", dtype=object)
    for o in ["LUNG_L", "LUNG_R", "HEART", "ESOPHAGUS", "CORD", "PTV", "GTV"]:
        org[blk(d["masks"][o][k].astype(float)) >= 0.5] = CODE[o]
    hot = np.fmax.reduce([np.nan_to_num(v) for v in imgs.values()]) > 0.05 * d["rx"]
    if not hot.any():
        return None
    r0, r1 = np.flatnonzero(hot.any(1))[[0, -1]]
    c0, c1 = np.flatnonzero(hot.any(0))[[0, -1]]
    s = (slice(max(r0 - 1, 0), r1 + 2), slice(max(c0 - 1, 0), c1 + 2))
    o, sp_ = d["grid"][0], d["grid"][1]
    xs = o[0] + (np.arange(cx) * b + (b - 1) / 2) * sp_[0]
    ys = o[1] + (np.arange(cy) * b + (b - 1) / 2) * sp_[1]
    out = {e: imgs[e][s] for e in imgs}
    out.update({"z": float(o[2] + k * sp_[2]), "hu": blk(d["hu"][k])[s], "org": org[s], "x": xs[s[1]], "y": ys[s[0]],
                "sheet": f"Dose z={o[2] + k * sp_[2]:.0f}"})
    return out


# ----------------------------------------------------------------------------- excel
def write_excel(d, reps, per_slice, rep_res, whole, natives, fls, g3d, out_xlsx):
    from openpyxl import Workbook
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter as L
    F, FB, FT = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True), Font(name="Arial", size=12, bold=True)
    FS, FSB = Font(name="Arial", size=8), Font(name="Arial", size=8, bold=True)
    ITAL = Font(name="Arial", size=8, italic=True, color="808080")
    HEAD = PatternFill("solid", start_color="DCE6F2")
    PASS, FAIL = PatternFill("solid", start_color="E2EFDA"), PatternFill("solid", start_color="FCE4D6")
    TYPEFILL = {"parallel": PatternFill("solid", start_color="DDEBF7"), "serial": PatternFill("solid", start_color="FFF2CC"),
                "target": PatternFill("solid", start_color="EDE7F6")}
    thin = Side(style="thin", color="BFBFBF")
    BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
    seq = lambda lo, hi: ColorScaleRule(start_type="num", start_value=lo, start_color="FFFFFF",  # noqa: E731
                                        mid_type="percentile", mid_value=50, mid_color="FDBB84",
                                        end_type="num", end_value=hi, end_color="B30000")
    div = lambda lim: ColorScaleRule(start_type="num", start_value=-lim, start_color="2166AC",  # noqa: E731
                                     mid_type="num", mid_value=0, mid_color="F7F7F7",
                                     end_type="num", end_value=lim, end_color="B2182B")

    def cell(ws, r, c, v, font=F, fill=None, fmt=None, align=None):
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            v = None
        if isinstance(v, np.generic):
            v = v.item()
        x = ws.cell(row=r, column=c, value=v)
        x.font = font
        if fill:
            x.fill = fill
        if fmt:
            x.number_format = fmt
        if align:
            x.alignment = Alignment(horizontal=align)
        return x

    def header(ws, r, c0, labels):
        for j, h in enumerate(labels):
            x = cell(ws, r, c0 + j, h, FB, HEAD)
            x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            x.border = BOX
    cal, ch = d["calib"], d["checks"]
    passed = lambda e, o: (sum(bool(rr["organs"][o][f"{e}_pass"]) for rr in rep_res if rr["organs"][o]["voxels"]),  # noqa: E731
                           sum(1 for rr in rep_res if rr["organs"][o]["voxels"]))

    # README
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    lines = [
        (f"Full patients - {d['patient']}: every engine against PortPy (Eclipse AAA), same plan, same beamlets, "
         "same CT voxels, one calibration rule", FT),
        ("Research use only. Not for clinical use.", F), ("", F),
        ("The engines", FB),
        ("PortPy (Eclipse AAA) - the reference and the main aim: its untruncated influence matrix (inf_matrix_full).", F),
        ("matRad (pyRadPlan, the Python port of matRad) - SVD pencil beam; PortPy's beamlets as two 2.5 mm rays each (Dec 8, "
         "'Matrad improved').", F),
        ("OpenTPS (collapsed cone) - one CCC beamlet per PortPy beamlet, PortPy's HU -> density, beam model tuned to PortPy's "
         "open fields (Dec 8, 'OpenTPS tuned').", F),
        ("matRad MC (pyRadMC, the matRad group's Monte Carlo) - one aperture per PortPy beamlet, 6 MV Ali-Rogers spectrum, point "
         f"source at SAD 1000 mm, water at CT density, {d['mc_meta']['n_plan']:.0e} histories per beam (Dec 15).", F),
        ("All four take Dec 8's plan with the same beamlet weights (sheets Fluence G...).", F),
        ("", F), ("Are all doses on the CT voxels? Yes", FB),
        (f"All four are compared on the same {d['n_voxels']:,} DICOM CT voxels inside PortPy's calculation box "
         f"({ch['dicom_spacing_mm'][0]:.2f} x {ch['dicom_spacing_mm'][1]:.2f} x {ch['dicom_spacing_mm'][2]:.0f} mm; the voxel list is "
         "identical in every input file, checked).", F),
        ("matRad, OpenTPS and matRad MC compute directly on those voxels (no resampling). PortPy's matrix is on its own "
         "2.93 x 2.93 x 3 mm dose voxels and is upsampled to each CT voxel centre by trilinear interpolation, by physical "
         "position (voxel_coordinate_XYZ_mm).", F),
        ("The DICOM CT and PortPy's CT have the same origin, spacing and size here (checked), so voxel index and physical "
         "position agree.", F),
        ("", F), ("Is the scaling the same? Now yes - see sheet Calibration", FB),
        ("One rule for every engine (Dec 8's): open fields (every beamlet at weight 1), the engine's dose kept only where "
         "PortPy's beam has dose, summed over beams; k = least squares engine -> PortPy over voxels above 20 % of PortPy's "
         "maximum. The plan dose then gets that k and the same support rule. One global factor per engine.", F),
        ("Each engine's factor under the earlier rules is on sheet Calibration (OpenTPS on Dec 8 had no same-support rule; "
         f"here that changes its factor by {cal['ot']['change_pct']:+.2f} %).", F),
        ("", F), ("Random slices and organ rules", FB),
        (f"{N_REPS} repetitions x {N_SLICES} CT slices, seed {SEED} (the slices of Dec 1 and Dec 8). Organs: +-{TOL_GY:g} Gy, "
         "engine - PortPy; parallel organs by mean dose, serial by Dmax (D5 % shown too), targets by D95.", F),
        (f"matRad MC carries statistical noise (median {d['noise_pct']:.1f} % per CT voxel above 50 % of the prescription), "
         "which raises Dmax and lowers D95 by itself; means are unaffected.", F),
        ("", F), ("Sheets", FB),
        ("Calibration - the scaling rule, each engine's factor before and now, and the voxel checks.", F),
        ("Engines - all engines against PortPy: organ metrics, passed repetitions, 3D gamma, ratios by tissue and by dose level.", F),
        ("Organs - organ types.  Summary - all 10 repetitions per engine.  Rep01..Rep10 - slices drawn and organ metrics.", F),
        (f"Dose z=... - CT | PortPy | matRad | OpenTPS | matRad MC | each engine - PortPy | organ map, as {BLOCK} x {BLOCK} "
         "CT-voxel means (2.94 mm = one PortPy dose voxel), cropped to > 5 % of the prescription, Gy (whole treatment). "
         "Below, the slice at full CT resolution.", F),
        ("Fluence G... - the plan's beamlet weights for one beam on PortPy's beamlets, identical for every engine.", F),
        ("Organ map codes: P = PTV, G = GTV, C = cord, E = oesophagus, H = heart, L = lung.", F),
    ]
    for i, (t, f) in enumerate(lines, 1):
        cell(ws, i, 1, t, f)
    ws.column_dimensions["A"].width = 160

    # Calibration
    ws = wb.create_sheet("Calibration")
    cell(ws, 1, 1, "One calibration rule for every engine, and the voxel checks", FT)
    cell(ws, 2, 1, "k: engine units -> PortPy units, least squares on the summed open fields above 20 % of PortPy's maximum, "
                   "engine dose kept only where PortPy's beam has dose. Plan dose (Gy) = k x plan / k_matRad x fractions.", F)
    header(ws, 4, 1, ["Engine", "k now", "k before", "Rule before", "Change (%)", "Open fields: relative RMS (> 20 %)",
                      "Open-field dose outside PortPy's support (%)", "Plan dose outside PortPy's support (%)"])
    for i, e in enumerate(ENG):
        c = cal[e]
        vals = [ENG_LABEL[e], c["k"], c["previous_k"], c["previous_rule"], c["change_pct"], c["open_relative_rms_above_20pct"],
                c["open_dose_outside_portpy_support_pct"], c["plan_dose_outside_portpy_support_pct"]]
        for j, v in enumerate(vals):
            cell(ws, 5 + i, 1 + j, v, F, fmt=[None, "0.0000E+00", "0.0000E+00", None, "+0.00;-0.00;0.00", "0.0%", "0.00", "0.00"][j])
    r = 6 + len(ENG)
    cell(ws, r, 1, "matRad's k fixes the Gy scale of PortPy's plan dose (Dec 8), so its plan dose does not change. The k of "
                   "matRad MC is in MeV/g per history, of OpenTPS in its engine's units: only the change matters.", FS)
    r += 2
    header(ws, r, 1, ["Check", "Result"])
    for lab, v in (("Same CT voxel list in every input file", ch["voxels_same_in_all_files"]),
                   ("PortPy's open fields identical in every input file", ch["portpy_open_fields_identical_in_all_files"]),
                   ("DICOM CT size (z, y, x)", " x ".join(str(v) for v in ch["dicom_ct_shape"])),
                   ("DICOM origin (mm)", ", ".join(f"{v:.2f}" for v in ch["dicom_origin_mm"])),
                   ("DICOM spacing (mm)", ", ".join(f"{v:.4g}" for v in ch["dicom_spacing_mm"])),
                   ("DICOM grid = the grid of the plan files", ch["grid_matches_plan_files"]),
                   ("Comparison voxels", d["n_voxels"])):
        r += 1
        cell(ws, r, 1, lab)
        cell(ws, r, 2, v if not isinstance(v, (bool, np.bool_)) else ("yes" if v else "NO"), F,
             PASS if v is True else (FAIL if v is False else None), "#,##0" if isinstance(v, int) else None)
    for j, w in enumerate([34, 16, 16, 42, 12, 18, 22, 22], 1):
        ws.column_dimensions[L(j)].width = w

    # Engines
    ws = wb.create_sheet("Engines")
    cell(ws, 1, 1, f"Every engine against {REF_LABEL}: engine - PortPy (Gy, whole treatment), all slices in PortPy's box", FT)
    labels = ["Organ", "Type", "Judged", "PortPy"]
    for e in ENG:
        labels += [f"{SHORT[e]}: judged diff, all slices", f"{SHORT[e]}: judged diff, mean of reps",
                   f"{SHORT[e]}: organ MEAN-DOSE diff", f"{SHORT[e]}: passed reps"]
    header(ws, 3, 1, labels)
    ws.row_dimensions[3].height = 32
    r = 4
    for o in ORGANS:
        x = whole[o]
        if not x["voxels"]:
            continue
        cell(ws, r, 1, LABEL[o], FB)
        cell(ws, r, 2, x["type"], F, TYPEFILL[x["type"]])
        cell(ws, r, 3, x["judged"], F, TYPEFILL[x["type"]])
        cell(ws, r, 4, x["ecl"][x["judged"]], F, fmt="0.00")
        for i, e in enumerate(ENG):
            c0 = 5 + 4 * i
            cell(ws, r, c0, x[f"{e}_diff_gy"], FB, PASS if x[f"{e}_pass"] else FAIL, "+0.00;-0.00;0.00", "center")
            rv = [rr["organs"][o][f"{e}_diff_gy"] for rr in rep_res if rr["organs"][o]["voxels"]]
            cell(ws, r, c0 + 1, float(np.mean(rv)) if rv else None, F, fmt="+0.00;-0.00;0.00", align="center")
            cell(ws, r, c0 + 2, x[e]["mean"] - x["ecl"]["mean"], F, fmt="+0.00;-0.00;0.00", align="center")
            p_, n_ = passed(e, o)
            cell(ws, r, c0 + 3, f"{p_} / {n_}", F, align="center")
        r += 1
    r += 1
    cell(ws, r, 1, "Organs passed (all slices)", FB, HEAD)
    for i, e in enumerate(ENG):
        n_ok = sum(bool(whole[o][f"{e}_pass"]) for o in ORGANS if whole[o]["voxels"])
        n_all = sum(1 for o in ORGANS if whole[o]["voxels"])
        cell(ws, r, 5 + 4 * i, f"{n_ok} / {n_all}", FB, HEAD, align="center")
    r += 1
    cell(ws, r, 1, "Judged diff = the organ's judged metric (D95 targets, Dmax serial, mean parallel), engine - PortPy, on all "
                   "slices (pass/fail colour). Mean of reps = the same metric averaged over the 10 random 10-slice "
                   "repetitions (sheet Summary; the draws overlap, read it as a slice-selection sensitivity check). Organ "
                   "MEAN-DOSE diff = difference of the organ's mean dose on all slices, whatever metric it is judged by.", FS)
    r += 2
    header(ws, r, 1, ["Whole plan (3D, CT voxels)"] + [ENG_LABEL[e] for e in ENG])
    rows_ = [("gamma 3%/3mm", lambda e: g3d[e]["g3"], "0.0%"), ("gamma 2%/2mm", lambda e: g3d[e]["g2"], "0.0%"),
             ("engine / PortPy in lung (> 50 % of max)", lambda e: g3d[e]["ratio"]["lung"], "0.000"),
             ("engine / PortPy in soft tissue", lambda e: g3d[e]["ratio"]["soft_tissue"], "0.000"),
             ("engine / PortPy in bone", lambda e: g3d[e]["ratio"]["bone"], "0.000"),
             ("open fields: relative RMS above 20 %", lambda e: cal[e]["open_relative_rms_above_20pct"], "0.0%")]
    for lab, fn, fmt in rows_:
        r += 1
        cell(ws, r, 1, lab)
        for i, e in enumerate(ENG):
            cell(ws, r, 2 + i, fn(e), F, fmt=fmt)
    r += 2
    header(ws, r, 1, ["PortPy dose band (voxels in the box)"] + [f"{SHORT[e]} / PortPy" for e in ENG] + ["Voxels"])
    for band in d["bands"]:
        r += 1
        cell(ws, r, 1, band["band"])
        for i, e in enumerate(ENG):
            cell(ws, r, 2 + i, band[e], F, fmt="0.000")
        cell(ws, r, 2 + len(ENG), band["n"], F, fmt="#,##0")
    if d.get("engines_png"):
        from openpyxl.drawing.image import Image as XLImage
        ws.add_image(XLImage(str(d["engines_png"])), f"{L(6 + 4 * len(ENG))}3")
    ws.column_dimensions["A"].width = 38
    for j in range(2, 5 + 4 * len(ENG)):
        ws.column_dimensions[L(j)].width = 14
    ws.freeze_panes = "B4"

    # Organs
    ws = wb.create_sheet("Organs")
    cell(ws, 1, 1, "Organ classification and the metric each organ is judged by", FT)
    header(ws, 3, 1, ["Organ", "Type", "Judged metric", "Also shown", "Why", "Voxels in PortPy's box"])
    for i, o in enumerate(ORGANS):
        typ, met, why = CLINICAL[o]
        r = 4 + i
        cell(ws, r, 1, LABEL[o], FB)
        cell(ws, r, 2, typ.capitalize(), F, TYPEFILL[typ])
        cell(ws, r, 3, {"mean": "Mean dose", "Dmax": "Dmax", "D95": "D95"}[met], F, TYPEFILL[typ])
        cell(ws, r, 4, "D5%" if typ == "serial" else "", F)
        cell(ws, r, 5, why, F)
        cell(ws, r, 6, whole[o]["voxels"], F, fmt="#,##0")
    cell(ws, 5 + len(ORGANS), 1, f"Tolerance: |engine - PortPy| <= {TOL_GY:g} Gy on the judged metric. PortPy computes dose only "
                                 "inside a box around the target, so organ metrics refer to the part of each organ in it.", F)
    for c, w in zip("ABCDEF", (16, 11, 15, 11, 80, 22)):
        ws.column_dimensions[c].width = w

    # Summary
    ws = wb.create_sheet("Summary")
    org_present = [o for o in ORGANS if whole[o]["voxels"]]
    cell(ws, 1, 1, f"Judged metric difference, engine - PortPy (Gy), {N_REPS} repetitions x {N_SLICES} random slices", FT)
    for bi, e in enumerate(ENG):
        top = 3 + bi * (N_REPS + 11)
        cell(ws, top, 1, f"{ENG_LABEL[e]} - PortPy", FB)
        header(ws, top + 1, 1, ["Repetition", "Slices (CT index)"] + [f"{LABEL[o]}\n{CLINICAL[o][0]} - {CLINICAL[o][1]}" for o in org_present])
        ws.row_dimensions[top + 1].height = 42
        first, last = top + 2, top + 1 + N_REPS
        for i, rr in enumerate(rep_res):
            r = first + i
            cell(ws, r, 1, f"Rep{i + 1:02d}", FB)
            cell(ws, r, 2, ", ".join(str(v + d["ct_index0"]) for v in rr["slices"]), FS)
            for j, o in enumerate(org_present):
                x = rr["organs"][o]
                if not x["voxels"]:
                    cell(ws, r, 3 + j, "not on slices", ITAL, align="center")
                else:
                    cell(ws, r, 3 + j, x[f"{e}_diff_gy"], F, PASS if x[f"{e}_pass"] else FAIL, "0.00", "center")
        r = last + 1
        for lab, fn in (("Mean", "AVERAGE"), ("SD", "STDEV"), ("Min", "MIN"), ("Max", "MAX")):
            cell(ws, r, 1, lab, FB, HEAD)
            for j in range(len(org_present)):
                col = L(3 + j)
                cell(ws, r, 3 + j, f"={fn}({col}{first}:{col}{last})", FB, HEAD, "0.00", "center")
            r += 1
        cell(ws, r, 1, "Passed (+-1 Gy)", FB, HEAD)
        for j in range(len(org_present)):
            col = L(3 + j)
            cell(ws, r, 3 + j, f'=COUNTIFS({col}{first}:{col}{last},"<={TOL_GY}",{col}{first}:{col}{last},">=-{TOL_GY}")'
                               f'&" / "&COUNT({col}{first}:{col}{last})', FB, HEAD, None, "center")
        r += 1
        cell(ws, r, 1, "All slices", FB)
        for j, o in enumerate(org_present):
            x = whole[o]
            cell(ws, r, 3 + j, x[f"{e}_diff_gy"], FB, PASS if x[f"{e}_pass"] else FAIL, "0.00", "center")
    r = 3 + len(ENG) * (N_REPS + 11)
    cell(ws, r, 1, "Organ values, all slices (Gy)", FT)
    r += 1
    mets = ("mean", "Dmax", "D5", "D95")
    header(ws, r, 1, ["Organ", "Type", "Metric", "PortPy"] + [SHORT[e] for e in ENG]
           + [f"{m_}: {n_}" for m_ in mets for n_ in ["PortPy"] + [SHORT[e] for e in ENG]])
    ws.row_dimensions[r].height = 32
    for o in org_present:
        r += 1
        x = whole[o]
        cell(ws, r, 1, LABEL[o], FB)
        cell(ws, r, 2, x["type"], F, TYPEFILL[x["type"]])
        cell(ws, r, 3, x["judged"], F, TYPEFILL[x["type"]])
        cell(ws, r, 4, x["ecl"][x["judged"]], F, fmt="0.00")
        for i, e in enumerate(ENG):
            cell(ws, r, 5 + i, x[e][x["judged"]], F, PASS if x[f"{e}_pass"] else FAIL, "0.00")
        c = 5 + len(ENG)
        for m_ in mets:
            for src in ["ecl"] + ENG:
                cell(ws, r, c, x[src][m_], F, fmt="0.00")
                c += 1
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 34
    for j in range(3, 30):
        ws.column_dimensions[L(j)].width = 12

    # Rep sheets
    for i, rr in enumerate(rep_res):
        ws = wb.create_sheet(f"Rep{i + 1:02d}")
        cell(ws, 1, 1, f"Repetition {i + 1}: {N_SLICES} random DICOM CT slices", FT)
        hdr = ["CT index", "DICOM file", "z (mm)", "Organs on slice", "Voxels > 10% Rx", "PortPy max (Gy)"]
        for e in ENG:
            hdr += [f"{SHORT[e]} max (Gy)", f"{SHORT[e]} mean diff (Gy)", f"{SHORT[e]} within 1 Gy (%)", f"{SHORT[e]} gamma 3%/3mm (%)"]
        header(ws, 3, 1, hdr + ["Dose sheet"])
        ws.row_dimensions[3].height = 32
        for j, k in enumerate(rr["slices"]):
            s = per_slice[k]
            r = 4 + j
            vals = [s["ct_index"], s["file"], s["z_mm"], ", ".join(LABEL[o] for o in s["organs"]), s["voxels_over_10pct_rx"], s["ecl_max"]]
            fmts = [None, None, "0.0", None, "#,##0", "0.0"]
            for e in ENG:
                vals += [s[f"{e}_max"], s[f"{e}_mean_diff_gy"], s[f"{e}_within_1gy_pct"], s[f"{e}_gamma_3pct_3mm_pct"]]
                fmts += ["0.0", "+0.00;-0.00;0.00", "0.0", "0.0"]
            for c, (v, f) in enumerate(zip(vals, fmts), 1):
                cell(ws, r, c, v, F, fmt=f)
            name = natives.get(k, {}).get("sheet")
            if name:
                x = cell(ws, r, len(vals) + 1, name, Font(name="Arial", size=10, color="0563C1", underline="single"))
                x.hyperlink = f"#'{name}'!A1"
        r = 6 + N_SLICES
        cell(ws, r, 1, "Organ metrics on these slices (Gy)", FT)
        r += 1
        header(ws, r, 1, ["Organ", "Type", "Judged", "Voxels", "PortPy"] + [SHORT[e] for e in ENG]
               + [f"{SHORT[e]} - PortPy" for e in ENG] + [f"{SHORT[e]} pass" for e in ENG]
               + ["PortPy mean"] + [f"{SHORT[e]} mean" for e in ENG])
        ws.row_dimensions[r].height = 32
        for o in ORGANS:
            x = rr["organs"][o]
            if not x["voxels"]:
                continue
            r += 1
            cell(ws, r, 1, LABEL[o], FB)
            cell(ws, r, 2, x["type"], F, TYPEFILL[x["type"]])
            cell(ws, r, 3, x["judged"], F, TYPEFILL[x["type"]])
            cell(ws, r, 4, x["voxels"], F, fmt="#,##0")
            cell(ws, r, 5, x["ecl"][x["judged"]], F, fmt="0.00")
            n = len(ENG)
            for q, e in enumerate(ENG):
                cell(ws, r, 6 + q, x[e][x["judged"]], F, fmt="0.00")
                cell(ws, r, 6 + n + q, f"={L(6 + q)}{r}-E{r}", FB, fmt="0.00")
                cell(ws, r, 6 + 2 * n + q, f'=IF(ABS({L(6 + n + q)}{r})<={TOL_GY},"pass","fail")', FB, PASS if x[f"{e}_pass"] else FAIL)
            cell(ws, r, 6 + 3 * n, x["ecl"]["mean"], F, fmt="0.00")
            for q, e in enumerate(ENG):
                cell(ws, r, 7 + 3 * n + q, x[e]["mean"], F, fmt="0.00")
        for c in range(1, 25):
            ws.column_dimensions[L(c)].width = (10, 13, 9, 40)[c - 1] if c <= 4 else 12

    # Dose sheets
    for k in sorted(natives):
        nv = natives[k]
        ws = wb.create_sheet(nv["sheet"])
        ny, nx = nv["ecl"].shape
        s = per_slice[k]
        cell(ws, 1, 1, f"Dose matrix, CT slice {s['ct_index']} ({s['file']}), z = {nv['z']:.1f} mm - Gy, whole treatment "
                       f"({d['nfx']} fx), {BLOCK} x {BLOCK} CT-voxel means (2.94 mm)", FT)
        cell(ws, 2, 1, f"Max on this slice (CT voxels): PortPy {s['ecl_max']:.1f}, "
                       + ", ".join(f"{SHORT[e]} {s[e + '_max']:.1f}" for e in ENG) + " Gy. Gamma 3%/3mm: "
                       + ", ".join(f"{SHORT[e]} {s[e + '_gamma_3pct_3mm_pct']:.1f} %" for e in ENG)
                       + ". Rows: y (mm), anterior at top. Columns: x (mm).", F)
        blocks = [("CT (HU, block mean)", nv["hu"], "ct"), ("PortPy", nv["ecl"], "dose")]
        blocks += [(SHORT[e], nv[e], "dose") for e in ENG]
        blocks += [(f"{SHORT[e]} - PortPy", nv[e] - nv["ecl"], "diff") for e in ENG]
        blocks += [("Organ map", nv["org"], "org")]
        vmax = float(np.nanmax([np.nanmax(nv[e]) for e in ["ecl"] + ENG]))
        dd = np.concatenate([(nv[e] - nv["ecl"]).ravel() for e in ENG])
        lim = max(1.0, float(np.nanpercentile(np.abs(dd), 99))) if np.isfinite(dd).any() else 1.0
        c0, top = 1, 4
        for title, M, kind in blocks:
            cell(ws, top, c0 + 1, title, FB)
            cell(ws, top + 1, c0, "y \\ x", FSB, HEAD)
            for j in range(nx):
                cell(ws, top + 1, c0 + 1 + j, round(float(nv["x"][j]), 1), FSB, HEAD, "0", "center")
            for i in range(ny):
                cell(ws, top + 2 + i, c0, round(float(nv["y"][i]), 1), FSB, HEAD, "0")
                for j in range(nx):
                    v = M[i, j]
                    if kind == "org":
                        if v:
                            cell(ws, top + 2 + i, c0 + 1 + j, v, FS, align="center")
                    elif kind == "ct":
                        cell(ws, top + 2 + i, c0 + 1 + j, int(round(float(v))), FS, fmt="0")
                    elif np.isfinite(v):
                        cell(ws, top + 2 + i, c0 + 1 + j, round(float(v), 2), FS, fmt="0.0")
            rng_ = f"{L(c0 + 1)}{top + 2}:{L(c0 + nx)}{top + 1 + ny}"
            if kind == "ct":
                ws.conditional_formatting.add(rng_, ColorScaleRule(start_type="num", start_value=-1000, start_color="595959",
                                                                   mid_type="num", mid_value=0, mid_color="D9D9D9",
                                                                   end_type="num", end_value=1000, end_color="FFFFFF"))
            elif kind == "dose":
                ws.conditional_formatting.add(rng_, seq(0, vmax))
            elif kind == "diff":
                ws.conditional_formatting.add(rng_, div(lim))
            for j in range(nx + 1):
                ws.column_dimensions[L(c0 + j)].width = 4.6 if j else 6
            c0 += nx + 3
        if nv.get("png"):
            from openpyxl.drawing.image import Image as XLImage
            pic_row = top + ny + 4
            cell(ws, pic_row - 1, 1, "The same slice at full CT resolution (organ outlines: PTV blue, GTV teal, cord amber, "
                                     "oesophagus pink, heart violet, lungs grey dashed)", FB)
            ws.add_image(XLImage(str(nv["png"])), f"B{pic_row}")
        ws.freeze_panes = ws.cell(row=top + 2, column=2)
        ws.sheet_view.zoomScale = 70

    # Fluence sheets
    for fl in fls:
        ws = wb.create_sheet(f"Fluence G{fl['gantry']:.0f}")
        cell(ws, 1, 1, f"Beamlet weights, beam gantry {fl['gantry']:.0f} deg (beam's-eye view, mm at the isocentre), relative "
                       "to the beam maximum. Every engine receives these weights", FT)
        cell(ws, 2, 1, f"{fl['n']} PortPy beamlets of {fl['wx']:g} x {fl['wy']:g} mm (Dec 8's plan). OpenTPS and matRad MC: one "
                       "beamlet per PortPy beamlet, same size and position. matRad: two 2.5 mm rays per beamlet. "
                       "Rows: BEV y (top = +y); columns: BEV x.", F)
        M, xs, ys = fl["grid"], fl["xs"], fl["ys"]
        c0, top = 1, 4
        for title, MM, kind in (("Weights (all engines)", M, "seq"), ("Difference between engines", np.where(np.isfinite(M), 0.0, np.nan), "div")):
            cell(ws, top, c0 + 1, title, FB)
            cell(ws, top + 1, c0, "y \\ x", FSB, HEAD)
            for j in range(MM.shape[1]):
                cell(ws, top + 1, c0 + 1 + j, round(float(xs[j]), 1), FSB, HEAD, "0.0", "center")
            for i in range(MM.shape[0]):
                cell(ws, top + 2 + i, c0, round(float(ys[i]), 1), FSB, HEAD, "0.0")
                for j in range(MM.shape[1]):
                    if np.isfinite(MM[i, j]):
                        cell(ws, top + 2 + i, c0 + 1 + j, round(float(MM[i, j]), 3), FS, fmt="0.00")
            rng_ = f"{L(c0 + 1)}{top + 2}:{L(c0 + MM.shape[1])}{top + 1 + MM.shape[0]}"
            ws.conditional_formatting.add(rng_, seq(0, 1) if kind == "seq" else div(0.25))
            for j in range(MM.shape[1] + 1):
                ws.column_dimensions[L(c0 + j)].width = 5.2 if j else 6
            c0 += MM.shape[1] + 3
        if fl.get("png"):
            from openpyxl.drawing.image import Image as XLImage
            pic_row = top + M.shape[0] + 5
            cell(ws, pic_row - 2, 1, "Beam's-eye view over the DRR; organs projected the same way (inside PortPy's box only).", FB)
            ws.add_image(XLImage(str(fl["png"])), f"B{pic_row}")
        ws.sheet_view.zoomScale = 80
    wb.save(out_xlsx)


class SlicePanels:
    OUTLINE = [("PTV", "#3987e5", "-"), ("GTV", "#199e70", "-"), ("CORD", "#c98500", "-"),
               ("ESOPHAGUS", "#d55181", "-"), ("HEART", "#9085e9", "-"),
               ("LUNG_L", "#d9d9d9", "--"), ("LUNG_R", "#d9d9d9", "--")]

    def __init__(self, d):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
        self.plt, self.d = plt, d
        self.seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#fdbb84", "#e34a33", "#7f0000"])
        self.div = LinearSegmentedColormap.from_list("div", ["#2166ac", "#f7f7f7", "#b2182b"])
        o, s, n = d["grid"]
        self.xc = o[0] + np.arange(n[2]) * s[0]
        self.yc = o[1] + np.arange(n[1]) * s[1]
        self.ext = [self.xc[0] - s[0] / 2, self.xc[-1] + s[0] / 2, self.yc[-1] + s[1] / 2, self.yc[0] - s[1] / 2]
        body = d["masks"]["BODY"].any(0)
        yy, xx = np.nonzero(body)
        self.box_x = (self.xc[xx.min()] - 10, self.xc[xx.max()] + 10)
        self.box_y = (self.yc[yy.min()] - 10, self.yc[yy.max()] + 10)

    def legend(self, fig, y):
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=c, ls=ls, lw=1.5, label=LABEL[o]) for o, c, ls in self.OUTLINE if o != "LUNG_R"]
        handles[-1].set_label("Lungs")
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=8, bbox_to_anchor=(0.5, y))

    def draw(self, fig, axes, k):
        plt, d = self.plt, self.d
        body = d["masks"]["BODY"][k]
        img = {e: np.where(body, d[e][k], np.nan) for e in ["ecl"] + ENG}
        vmax = float(np.nanmax([np.nanmax(img["ecl"])] + [np.nanpercentile(img[e], 99.9) for e in ENG]))
        low = np.fmax.reduce([np.nan_to_num(v) for v in img.values()]) < 0.05 * d["rx"]
        diffs = {e: img[e] - img["ecl"] for e in ENG}
        allv = np.concatenate([v[~low & body] for v in diffs.values()])
        lim = max(1.0, float(np.nanpercentile(np.abs(allv), 99))) if allv.size else 1.0
        org_img = {o: d["masks"][o][k].astype(float) for o, _, _ in self.OUTLINE}
        z = d["grid"][0][2] + k * d["grid"][1][2]
        panels = [(img["ecl"], self.seq, 0, vmax, "PortPy")]
        panels += [(img[e], self.seq, 0, vmax, SHORT[e]) for e in ENG]
        panels += [(diffs[e], self.div, -lim, lim, f"{SHORT[e]} - PortPy") for e in ENG]
        for a, (M, cm, lo, hi, t) in zip(axes, panels):
            alpha = 0.85 if lo == 0 else 0.9
            a.imshow(d["hu"][k], cmap="gray", vmin=-1000, vmax=400, extent=self.ext, interpolation="bilinear")
            norm = plt.Normalize(lo, hi)
            Mv = np.nan_to_num(M)
            rgba = cm(norm(Mv))
            strength = np.clip(np.abs(Mv) / (hi if lo == 0 else lim), 0, 1)
            rgba[..., 3] = np.where(low | ~np.isfinite(M), 0.0, alpha * (0.25 + 0.75 * strength))
            a.imshow(rgba, extent=self.ext, interpolation="nearest")
            for o, col, ls in self.OUTLINE:
                if org_img[o].any():
                    a.contour(self.xc, self.yc, org_img[o], levels=[0.5], colors=[col], linewidths=1.0, linestyles=ls)
            a.set_xlim(*self.box_x)
            a.set_ylim(self.box_y[1], self.box_y[0])
            a.set_title(f"{t}, CT slice {k + d['ct_index0']} (z {z:.0f} mm)", fontsize=8)
            a.tick_params(labelsize=7)
            a.set_xlabel("x (mm)", fontsize=7)
            a.set_ylabel("y (mm), anterior up", fontsize=7)
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), ax=a, fraction=0.035)
            cb.set_label("Gy", fontsize=7)


def slice_pictures(d, natives, out_dir):
    sp = SlicePanels(d)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, nv in natives.items():
        fig, ax = sp.plt.subplots(1, 7, figsize=(30, 3.9))
        sp.draw(fig, ax, k)
        sp.legend(fig, 1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        nv["png"] = out_dir / f"slice_{k:03d}.png"
        fig.savefig(nv["png"], dpi=80)
        sp.plt.close(fig)


def fluence_pictures(d, fls, out_dir):
    sp = SlicePanels(d)
    plt = sp.plt
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = {o: (c, ls) for o, c, ls in SlicePanels.OUTLINE}
    for b, fl in enumerate(fls):
        wx, wy = fl["wx"], fl["wy"]
        xs = np.arange(fl["xs"][0] - wx / 2 - 30, fl["xs"][-1] + wx / 2 + 30, 1.0)
        ys = np.arange(fl["ys"][0] + wy / 2 + 30, fl["ys"][-1] - wy / 2 - 30, -1.0)
        img, org = drr_and_organs(d, b, xs, ys, (1, 1))
        fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.2))
        ax.imshow(img, cmap="gray", extent=[xs[0], xs[-1], ys[-1], ys[0]], origin="upper")
        e = [fl["xs"][0] - wx / 2, fl["xs"][-1] + wx / 2, fl["ys"][-1] - wy / 2, fl["ys"][0] + wy / 2]
        M = fl["grid"]
        rgba = sp.seq(np.nan_to_num(M))
        rgba[..., 3] = np.where(np.isfinite(M), 0.75 * (0.3 + 0.7 * np.nan_to_num(M)), 0.0)
        ax.imshow(rgba, extent=e, origin="upper", interpolation="nearest")
        for o, m in org.items():
            if m.any():
                c, ls = cols[o]
                ax.contour(xs, ys, m.astype(float), levels=[0.5], colors=[c], linewidths=1.2, linestyles=ls)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(ys[-1], ys[0])
        ax.set_title(f"Beam gantry {fl['gantry']:.0f} deg: the plan's beamlet weights (all engines),\nover the DRR, organs projected (inside PortPy's box only)",
                     fontsize=9)
        ax.set_xlabel("BEV x (mm, at isocentre)", fontsize=8)
        ax.set_ylabel("BEV y (mm)", fontsize=8)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=sp.seq), ax=ax, fraction=0.04)
        cb.set_label("relative weight", fontsize=7)
        sp.legend(fig, 1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fl["png"] = out_dir / f"beam_G{fl['gantry']:03.0f}.png"
        fig.savefig(fl["png"], dpi=90)
        plt.close(fig)



def figures(d, reps, rep_res, whole, fig_dir):
    sp = SlicePanels(d)
    plt = sp.plt
    for i, r in enumerate(reps):
        fig, axes = plt.subplots(len(r), 7, figsize=(30, 3.6 * len(r)))
        for row, k in enumerate(r):
            sp.draw(fig, axes[row], k)
        sp.legend(fig, 0.997)
        fig.suptitle(f"{d['patient']}, repetition {i + 1}: {len(r)} random CT slices. Dose (Gy, whole treatment) over the CT; "
                     f"shown where any engine gives > 5 % of {d['rx']:.0f} Gy", y=0.999, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(fig_dir / f"rep{i + 1:02d}_slices.png", dpi=60)
        plt.close(fig)
    org = [o for o in ORGANS if whole[o]["voxels"]]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.axhspan(-TOL_GY, TOL_GY, color="#e6e6e6", zorder=0)
    ax.axhline(0, color="#999", lw=0.8)
    offs = np.linspace(-0.25, 0.25, len(ENG))
    for off, e in zip(offs, ENG):
        for x, o in enumerate(org):
            v = [rr["organs"][o][f"{e}_diff_gy"] for rr in rep_res if rr["organs"][o]["voxels"]]
            ax.scatter(np.full(len(v), x + off), v, s=14, color=COLOR[e], alpha=0.5, zorder=2,
                       label=f"{ENG_LABEL[e]} - PortPy" if x == 0 else None)
            ax.scatter([x + off], [whole[o][f"{e}_diff_gy"]], s=60, marker="D", color=COLOR[e], edgecolor="white", zorder=3)
    ax.set_xticks(range(len(org)), [f"{LABEL[o]}\n{CLINICAL[o][1]}" for o in org], fontsize=8)
    ax.set_ylabel("engine - PortPy (Gy)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title(f"{d['patient']}: judged metric difference per repetition (dots) and all slices (diamonds); "
                 f"grey band = +-{TOL_GY:g} Gy", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "organ_metric_differences.png", dpi=120)
    plt.close(fig)


def engines_figure(d, whole, bands, g3d, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    org = [o for o in ORGANS if whole[o]["voxels"]]
    x = np.arange(len(org))
    w = 0.8 / len(ENG)
    offs = (np.arange(len(ENG)) - (len(ENG) - 1) / 2) * w
    ax = axes[0]
    ax.axhspan(-TOL_GY, TOL_GY, color="#e6e6e6", zorder=0)
    for off, e in zip(offs, ENG):
        ax.bar(x + off, [whole[o][e]["mean"] - whole[o]["ecl"]["mean"] for o in org], w, color=COLOR[e], label=ENG_LABEL[e])
    ax.axhline(0, color="#666", lw=0.8)
    ax.set_xticks(x, [LABEL[o] for o in org], fontsize=8, rotation=20)
    ax.set_ylabel("mean dose, engine - PortPy (Gy)")
    ax.set_title("Mean organ dose difference (grey = +-1 Gy)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    xb = np.arange(len(bands))
    for off, e in zip(offs, ENG):
        ax.bar(xb + off, [b[e] for b in bands], w, color=COLOR[e], label=SHORT[e])
    ax.axhline(1, color="#666", lw=0.8)
    ax.set_xticks(xb, [b["band"] for b in bands], fontsize=8, rotation=20)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("engine / PortPy (mean over band)")
    ax.set_title("Dose ratio by PortPy dose level", fontsize=10, loc="left")
    ax = axes[2]
    xg = np.arange(2)
    for off, e in zip(offs, ENG):
        v = [100 * g3d[e]["g3"], 100 * g3d[e]["g2"]]
        bars = ax.bar(xg + off, v, w, color=COLOR[e], label=SHORT[e])
        for bb, vv in zip(bars, v):
            ax.text(bb.get_x() + bb.get_width() / 2, vv + 0.5, f"{vv:.1f}", ha="center", fontsize=7)
    ax.set_xticks(xg, ["3 % / 3 mm", "2 % / 2 mm"])
    ax.set_ylim(50, 103)
    ax.set_ylabel("3D gamma pass rate vs PortPy (%)")
    ax.set_title("3D gamma, global, > 10 % of max", fontsize=10, loc="left")
    fig.suptitle(f"{d['patient']}: every engine against PortPy (Eclipse AAA), same plan, same CT voxels, one calibration rule",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_51")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))   # the rt_agent repo
    ap.add_argument("--out", default=None, help="default: <this folder>/<patient>")
    ap.add_argument("--mc-previous-k", type=float, default=None)
    a = ap.parse_args()
    out = Path(a.out or Path(__file__).resolve().parent / a.patient)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    d = load(a)
    print("loaded", json.dumps(d["calib"], indent=1), d["checks"], f"noise {d['noise_pct']:.2f}%", flush=True)
    sp_zyx = d["grid"][1][::-1]
    g3d = {}
    for e in ENG:
        g3, n3 = gamma3d(d["ecl"], d[e], sp_zyx)
        g2, _ = gamma3d(d["ecl"], d[e], sp_zyx, dd=0.02, dta_mm=2.0)
        g3d[e] = {"g3": g3, "g2": g2, "points": n3, "ratio": tissue_ratio(d, e)}
        print(e, g3d[e], flush=True)
    reps, per_slice, rep_res, whole = run(d)
    print("metrics done", flush=True)
    d["bands"] = dose_bands(d)
    d["engines_png"] = fig_dir / "engines_vs_portpy.png"
    engines_figure(d, whole, d["bands"], g3d, d["engines_png"])
    natives = {k: v for k in per_slice if (v := block_slice(d, k)) is not None}
    slice_pictures(d, natives, fig_dir / "slices")
    fls = fluences(d)
    fluence_pictures(d, fls, fig_dir / "fluence")
    figures(d, reps, rep_res, whole, fig_dir)
    print("figures done", flush=True)
    xlsx = out / f"Dec15_{a.patient}_PortPy_vs_all_engines.xlsx"
    write_excel(d, reps, per_slice, rep_res, whole, natives, fls, g3d, xlsx)

    def js(o):
        if isinstance(o, dict):
            return {str(k): js(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [js(v) for v in o]
        if isinstance(o, np.generic):
            o = o.item()
        if isinstance(o, np.ndarray):
            return js(o.tolist())
        return None if isinstance(o, float) and not np.isfinite(o) else o
    summary = {"patient": a.patient, "n_voxels": d["n_voxels"], "rx": d["rx"], "seed": SEED, "tolerance_gy": TOL_GY, "reference": REF_LABEL,
               "engines": ENG_LABEL, "checks": d["checks"], "calibration": d["calib"],
               "mc_noise_median_pct_above_50pct_rx": d["noise_pct"], "plan_3d": g3d, "dose_bands": d["bands"],
               "organs_all_slices": whole,
               "repetitions": [{"slices_ct_index": [k + d["ct_index0"] for k in rr["slices"]], "organs": rr["organs"]}
                               for rr in rep_res],
               "slices": {str(k + d["ct_index0"]): v for k, v in per_slice.items()}}
    (out / f"Dec15_{a.patient}_all_engines_summary.json").write_text(json.dumps(js(summary), indent=1))
    print("wrote", xlsx, flush=True)


if __name__ == "__main__":
    main()
