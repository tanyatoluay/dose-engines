"""Check the computed dose influence matrix against the treatment planning system.

The PortPy dataset ships, for every patient, a delivered-style IMRT plan (RTPLAN with
dynamic MLC leaf sequences and monitor units) and the dose Eclipse calculated for it
(RTDOSE). Integrating the leaf motion gives each beam's fluence; averaging it over each
of our beamlets gives a beamlet intensity vector x, and our matrix gives dose = A x.
If the matrix is right this reproduces the RTDOSE, up to one global calibration factor
(pyRadPlan's generic machine is not calibrated to Eclipse's monitor units).

Beams with a rotated collimator are handled by rotating the sample points into the
leaf frame; leaf transmission and the dosimetric leaf gap are modelled as Eclipse does.

Reported: the calibration factor (should be similar for all patients), the fraction of
the MLC fluence our beamlet grid covers, a global 3 %/3 mm gamma pass rate, and DVH
metrics from both doses.
"""
from __future__ import annotations

import h5py
import numpy as np
import pydicom
import scipy.sparse as sp
from scipy.ndimage import map_coordinates


# ----------------------------------------------------------------------- MLC fluence
def _beam_sequences(plan_path):
    """Per treatment beam: gantry, MU per fraction, and its control points as
    (cumulative weight, jaw x1,x2, jaw y1,y2, leaf boundaries, leaves X1, leaves X2)."""
    ds = pydicom.dcmread(plan_path)
    mu = {int(r.ReferencedBeamNumber): float(r.BeamMeterset)
          for r in ds.FractionGroupSequence[0].ReferencedBeamSequence if "BeamMeterset" in r}
    beams = []
    for b in ds.BeamSequence:
        if getattr(b, "TreatmentDeliveryType", "TREATMENT") != "TREATMENT":
            continue
        n = int(b.BeamNumber)
        if mu.get(n, 0) <= 0:
            continue
        bounds = None
        for d in b.BeamLimitingDeviceSequence:
            if d.RTBeamLimitingDeviceType in ("MLCX", "MLCY"):
                bounds = np.asarray(d.LeafPositionBoundaries, float)
                mlc_type = d.RTBeamLimitingDeviceType
        state = {"ASYMX": (-200.0, 200.0), "ASYMY": (-200.0, 200.0), "X": (-200.0, 200.0),
                 "Y": (-200.0, 200.0), "MLC": None}
        cps = []
        final = float(getattr(b, "FinalCumulativeMetersetWeight", 1.0) or 1.0)
        for cp in b.ControlPointSequence:
            for p in cp.get("BeamLimitingDevicePositionSequence", []):
                v = np.asarray(p.LeafJawPositions, float)
                t = p.RTBeamLimitingDeviceType
                if t in ("MLCX", "MLCY"):
                    state["MLC"] = v
                else:
                    state[t] = tuple(v)
            jx = state["ASYMX"] if "ASYMX" in state else state["X"]
            jy = state["ASYMY"] if "ASYMY" in state else state["Y"]
            mlc = state["MLC"]
            half = len(mlc) // 2 if mlc is not None else 0
            cps.append((float(cp.CumulativeMetersetWeight) / final, jx, jy,
                        None if mlc is None else mlc[:half].copy(),
                        None if mlc is None else mlc[half:].copy()))
        g = float(b.ControlPointSequence[0].GantryAngle)
        coll = float(getattr(b.ControlPointSequence[0], "BeamLimitingDeviceAngle", 0.0) or 0.0)
        beams.append({"number": n, "gantry": g, "collimator": coll, "mu": mu[n], "bounds": bounds,
                      "mlc_type": mlc_type if bounds is not None else None, "cps": cps})
    return beams


def fluence_at(beam, X, Y, n_sub=4, transmission=0.0, dlg_mm=0.0):
    """MU-weighted fluence (MU per fraction) at isocentre-plane points (IEC beam-limiting
    device coordinates, mm). Leaves and jaws move linearly between control points.

    transmission: fraction of the beam passing through closed leaves (inside the jaws);
    dlg_mm: dosimetric leaf gap, the extra effective opening of each leaf pair from the
    rounded leaf ends (Eclipse models both; typical Varian values ~0.015 and ~1.5 mm)."""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    if beam["mlc_type"] == "MLCY":           # leaves travel along Y: swap roles
        X, Y = Y, X
    bounds = beam["bounds"]
    pair = np.clip(np.searchsorted(bounds, Y) - 1, 0, len(bounds) - 2)
    inside_pairs = (Y >= bounds[0]) & (Y <= bounds[-1])
    flu = np.zeros_like(X)
    cps = beam["cps"]
    for k in range(len(cps) - 1):
        w0, jx0, jy0, a0, b0 = cps[k]
        w1, jx1, jy1, a1, b1 = cps[k + 1]
        dw = w1 - w0
        if dw <= 0:
            continue
        open_frac = np.zeros_like(X)
        for s in range(n_sub):
            t = (s + 0.5) / n_sub
            a = a0 + t * (a1 - a0)
            b = b0 + t * (b1 - b0)
            jx = (jx0[0] + t * (jx1[0] - jx0[0]), jx0[1] + t * (jx1[1] - jx0[1]))
            jy = (jy0[0] + t * (jy1[0] - jy0[0]), jy0[1] + t * (jy1[1] - jy0[1]))
            leaf = (X > a[pair] - dlg_mm / 2) & (X < b[pair] + dlg_mm / 2) & inside_pairs
            if beam["mlc_type"] == "MLCY":
                jaw = (Y > jx[0]) & (Y < jx[1]) & (X > jy[0]) & (X < jy[1])
            else:
                jaw = (X > jx[0]) & (X < jx[1]) & (Y > jy[0]) & (Y < jy[1])
            open_frac += jaw * (leaf + transmission * ~leaf)
        flu += dw * open_frac / n_sub
    return flu * beam["mu"]


def beamlet_intensities(h5, plan_path, flip_x=1, flip_z=1, n_pts=5, coll_sign=1,
                        transmission=0.0, dlg_mm=0.0):
    """Beamlet intensity vector (MU per fraction, beamlet-area average of the MLC fluence)
    and the fraction of each beam's total fluence our beamlets cover.

    Our beamlet grid is laid out at collimator 0; a plan beam with a rotated collimator
    has its leaves and jaws in a frame turned by the collimator angle, so the sample
    points are rotated into that frame (`coll_sign` picks the rotation sense)."""
    gantry = h5["beams/gantry_deg"][:]
    bix = h5["beamlets/beam_index"][:]
    bev = h5["beamlets/bev_xz_mm"][:].astype(float)
    w = float(h5.attrs["bixel_width_mm"])
    plan_beams = _beam_sequences(plan_path)
    x = np.zeros(len(bix))
    coverage = []
    off = (np.arange(n_pts) + 0.5) / n_pts * w - w / 2
    ox, oz = np.meshgrid(off, off, indexing="ij")
    for b_idx, g in enumerate(gantry):
        match = [pb for pb in plan_beams if abs(((pb["gantry"] - g + 180) % 360) - 180) < 0.5]
        if not match:
            raise ValueError(f"no RTPLAN beam at gantry {g}")
        pb = match[0]
        sel = np.flatnonzero(bix == b_idx)
        px = flip_x * (bev[sel, 0][:, None] + ox.ravel()[None])
        pz = flip_z * (bev[sel, 1][:, None] + oz.ravel()[None])
        th = np.deg2rad(coll_sign * pb["collimator"])
        if th:
            c, s_ = np.cos(th), np.sin(th)
            px, pz = c * px + s_ * pz, -s_ * px + c * pz
        f = fluence_at(pb, px.ravel(), pz.ravel(), transmission=transmission,
                       dlg_mm=dlg_mm).reshape(px.shape)
        x[sel] = f.mean(1)
        # total fluence on a 2.5 mm grid over the jaw opening, to see what the beamlets miss
        jx = (min(c[1][0] for c in pb["cps"]), max(c[1][1] for c in pb["cps"]))
        jy = (min(c[2][0] for c in pb["cps"]), max(c[2][1] for c in pb["cps"]))
        gx, gy = np.meshgrid(np.arange(jx[0], jx[1], 2.5) + 1.25, np.arange(jy[0], jy[1], 2.5) + 1.25)
        total = fluence_at(pb, gx.ravel(), gy.ravel(), transmission=transmission,
                           dlg_mm=dlg_mm).sum() * 2.5 * 2.5
        coverage.append(float(x[sel].sum() * w * w / total) if total > 0 else float("nan"))
    return x, coverage


# ---------------------------------------------------------------------------- gamma
def gamma_pass_rate(ref, ev, spacing_mm, dd=0.03, dta_mm=3.0, cutoff=0.10, step_mm=1.0):
    """Global gamma (dose difference dd x max(ref), distance dta_mm) of `ev` against `ref`,
    both on the same grid; evaluated where ref > cutoff x max(ref). The evaluated dose is
    interpolated at sub-voxel shifts on a `step_mm` lattice inside the DTA sphere."""
    dmax = float(ref.max())
    pts = np.argwhere(ref > cutoff * dmax)
    rv = ref[tuple(pts.T)]
    sp_ = np.asarray(spacing_mm, float)          # z, y, x
    r = np.arange(-dta_mm, dta_mm + 1e-6, step_mm)
    shifts = np.array([(a, b, c) for a in r for b in r for c in r if a * a + b * b + c * c <= dta_mm ** 2])
    best = np.full(len(pts), np.inf)
    for s in shifts:
        coords = (pts + s / sp_).T
        e = map_coordinates(ev, coords, order=1, mode="nearest")
        g2 = ((e - rv) / (dd * dmax)) ** 2 + (s ** 2).sum() / dta_mm ** 2
        best = np.minimum(best, g2)
    return float((best <= 1.0).mean()), int(len(pts))


# --------------------------------------------------------------------------- driver
def validate_h5(h5_path, plan_path, structures: dict[str, str] | None = None,
                transmission: float = 0.015, dlg_mm: float = 1.5) -> dict:
    """Compare A x (x from the RTPLAN's MLC sequences) with the RTDOSE stored in the cache.
    transmission / dlg_mm: MLC leaf transmission and dosimetric leaf gap used to rebuild
    the delivered fluence (typical Varian Millennium values; the plan does not carry them).
    `structures`: canonical -> ROI name, for the DVH metrics (default: the cache's map)."""
    import json
    with h5py.File(h5_path, "r") as h5:
        if "reference_dose" not in h5:
            raise ValueError("cache has no reference RTDOSE")
        A = sp.csc_matrix((h5["dij/data"][:], h5["dij/indices"][:], h5["dij/indptr"][:]),
                          shape=tuple(h5["dij"].attrs["shape"]))
        norm = float(h5["dij"].attrs["normalization"])
        ref = h5["reference_dose/dose_gy"][:].astype(float)
        nfx = int(h5.attrs["n_fractions"])
        shape = tuple(int(v) for v in h5["dose_grid"].attrs["shape_zyx"])
        spacing_zyx = h5["dose_grid"].attrs["spacing_xyz_mm"][::-1]
        hu = h5["dose_grid/hu"][:].astype(float)
        smap = structures or json.loads(h5.attrs["structure_map"])
        vox = {c: h5[f"structures/{roi}/voxels"][:] for c, roi in smap.items()
               if f"structures/{roi}" in h5}
        best = None
        rotated = any(b["collimator"] % 360 for b in _beam_sequences(plan_path))
        for fx_, fz_, cs in [(a, b, c) for a in (1, -1) for b in (1, -1) for c in ((1, -1) if rotated else (1,))]:
            x, cov = beamlet_intensities(h5, plan_path, fx_, fz_, coll_sign=cs,
                                         transmission=transmission, dlg_mm=dlg_mm)
            raw = np.asarray(A @ x).ravel() / norm * nfx          # total dose, uncalibrated
            raw = raw.reshape(shape)
            m = ref > 0.2 * ref.max()
            k = float((raw[m] * ref[m]).sum() / (raw[m] ** 2).sum())   # least-squares scale
            err = float(np.sqrt(((k * raw[m] - ref[m]) ** 2).mean()))
            if best is None or err < best["rms"]:
                best = {"flip": (fx_, fz_), "coll_sign": cs, "k": k, "rms": err, "dose": k * raw, "coverage": cov}
    dose = best["dose"]
    gpr, n = gamma_pass_rate(ref, dose, spacing_zyx)
    gpr2, _ = gamma_pass_rate(ref, dose, spacing_zyx, dd=0.02, dta_mm=2.0)
    flat_d, flat_r = dose.ravel(), ref.ravel()
    hi = ref > 0.5 * ref.max()                 # ours / TPS by tissue, in the high-dose region
    ratio = {name: (round(float(np.mean(dose[hi & sel] / ref[hi & sel])), 4) if (hi & sel).any() else None)
             for name, sel in [("lung", hu < -500), ("soft_tissue", (hu >= -500) & (hu < 300)),
                               ("bone", hu >= 300)]}

    def metrics(d):
        out = {}
        for c, v in vox.items():
            if len(v) == 0:
                continue
            dv = d[v]
            out[c] = {"mean": round(float(dv.mean()), 2), "max": round(float(dv.max()), 2)}
            if c == "PTV":
                out[c]["D95"] = round(float(np.percentile(dv, 5)), 2)
            if c == "LUNGS_NOT_GTV":
                out[c]["V20"] = round(float((dv >= 20).mean() * 100), 2)
        return out
    return {"calibration_gy_per_unit": best["k"], "flip_xz": best["flip"], "collimator_sign": best["coll_sign"],
            "mlc_model": {"transmission": transmission, "dlg_mm": dlg_mm},
            "rms_gy_above_20pct": round(best["rms"], 3),
            "beamlet_coverage_of_fluence": [round(c, 3) for c in best["coverage"]],
            "dose_ratio_by_tissue": ratio,
            "gamma_3pct_3mm": round(gpr, 4), "gamma_2pct_2mm": round(gpr2, 4), "gamma_points": n,
            "ours": metrics(flat_d), "tps": metrics(flat_r), "dose": dose, "ref": ref}


__all__ = ["fluence_at", "beamlet_intensities", "gamma_pass_rate", "validate_h5"]
