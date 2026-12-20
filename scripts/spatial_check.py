"""Is the PortPy (Eclipse) vs pyRadPlan difference spatial, or dose model?

    .venv/bin/python scripts/spatial_check.py --patient Lung_Patient_101

Uses the outputs of compare_dose_matrices.py (open fields) and ct_grid_plan.py (plan, Gy), which
place PortPy's dose in the DICOM frame by physical position (ct_grid.portpy_on_dicom_grid).

1. Pixel spacing. PortPy's CT_MetaData gives 0.98 mm, but its dose-voxel coordinates
   (voxel_coordinate_XYZ_mm) line up with the CT blocks of its ct_to_dose_voxel_map only for
   0.9765625 mm. The DICOM says 0.98: placing PortPy by voxel index would be ~1 mm off, which
   is why the comparison places it by physical position instead.
2. Shift scan: best rigid shift of pyRadPlan's dose onto PortPy's on the CT grid, per open-field
   beam and for the plan (integer CT voxels, parabola for the sub-voxel part). Shifts that flip
   sign between opposed beams are depth-dose shape, not geometry.
3. Native grid: PortPy's own numbers at its own dose-voxel centres (no interpolation of PortPy),
   pyRadPlan sampled (trilinear, from its CT-grid dose) at those same physical points. Gamma
   and organ doses there, next to the CT-grid numbers.
4. Cord profiles in Gy vs mm through the cord centre (axial slice of PortPy's max cord dose):
   PortPy's samples vs pyRadPlan's continuous line, and where each crosses fixed dose levels on
   the steep edge. A constant offset over levels = spatial; a level-dependent one = shape.

Writes results/ct_grid/<patient>/spatial_check/{spatial_check.json, cord_profiles.png}.
Research use only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rt_agent.dicom.ct_grid import crop_box, dicom_ct_geometry, portpy_dose_lattice, to_volume  # noqa: E402
from rt_agent.dicom.validate import gamma_pass_rate  # noqa: E402

TRUE_SPACING = 0.9765625


def spacing_check(pdir: Path) -> dict:
    with h5py.File(pdir / "OptimizationVoxels_Data.h5") as f:
        m = f["ct_to_dose_voxel_map"][:]
        X = f["voxel_coordinate_XYZ_mm"][:]
    ct = json.loads((pdir / "CT_MetaData.json").read_text())
    o = np.asarray(ct["origin_xyz_mm"], float)
    k, j, i = np.nonzero(m >= 0)
    idx = m[k, j, i]
    cnt = np.bincount(idx)
    out = {"ct_metadata_spacing_xyz_mm": ct["resolution_xyz_mm"]}
    for sp in (ct["resolution_xyz_mm"][0], TRUE_SPACING):
        c = np.stack([np.bincount(idx, o[0] + i * sp) / cnt, np.bincount(idx, o[1] + j * sp) / cnt], 1)
        d = X[:, :2] - c
        out[f"portpy_coord_minus_ct_block_centre_mm_at_{sp}"] = {
            "mean_xy": d.mean(0).round(3).tolist(), "min_xy": d.min(0).round(3).tolist(),
            "max_xy": d.max(0).round(3).tolist()}
    return out


def fit_shift(ref, ev, rng=3, rngz=1):
    """Best integer shift (z, y, x) of ev onto ref (RMS above 20 % of max, scale refitted),
    with a parabolic sub-voxel refinement per axis."""
    core = (slice(rngz, -rngz), slice(rng, -rng), slice(rng, -rng))
    msk = (ref > 0.2 * ref.max())[core]
    rv = ref[core][msk]
    res = {}
    for dz in range(-rngz, rngz + 1):
        for dy in range(-rng, rng + 1):
            for dx in range(-rng, rng + 1):
                e = np.roll(ev, (dz, dy, dx), (0, 1, 2))[core][msk]
                kk = float((e * rv).sum() / (e * e).sum())
                res[(dz, dy, dx)] = float(np.sqrt(((kk * e - rv) ** 2).mean()) / ref.max())
    best = min(res, key=res.get)
    sub = []
    for a in range(3):
        lo, hi = list(best), list(best)
        lo[a] -= 1
        hi[a] += 1
        if tuple(lo) in res and tuple(hi) in res:
            f0, fm, fp = res[best], res[tuple(lo)], res[tuple(hi)]
            den = fm - 2 * f0 + fp
            sub.append(best[a] + (0.5 * (fm - fp) / den if den > 0 else 0.0))
        else:
            sub.append(float(best[a]))
    return {"best_int_zyx": list(best), "best_subvoxel_zyx": [round(v, 2) for v in sub],
            "rms_at_zero": round(res[(0, 0, 0)], 4), "rms_at_best": round(res[best], 4)}


def edge_positions(x, ref, xe, ev, levels):
    """Position (mm) where each curve crosses each dose level on its steepest crossing."""
    def cross(x, y, lv):
        s = np.flatnonzero(np.diff(np.sign(y - lv)) != 0)
        if not len(s):
            return None
        t = s[np.argmax(np.abs(np.diff(y))[s] / np.diff(x)[s])]
        return float(x[t] + (lv - y[t]) * (x[t + 1] - x[t]) / (y[t + 1] - y[t]))
    out = []
    for lv in levels:
        a, b = cross(x, ref, lv), cross(xe, ev, lv)
        out.append({"level_gy": round(float(lv), 2), "portpy_mm": a, "pyradplan_mm": b,
                    "shift_mm": None if a is None or b is None else round(b - a, 2)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_101")
    args = ap.parse_args()
    pdir = ROOT / "data" / "data" / args.patient
    base = ROOT / "results" / "ct_grid" / args.patient
    out = base / "spatial_check"
    out.mkdir(parents=True, exist_ok=True)
    res = {"patient": args.patient, "spacing": spacing_check(pdir)}

    geom = dicom_ct_geometry(ROOT / "data" / "dicom" / args.patient)
    of = np.load(base / "open_fields" / "open_fields_on_ct_grid.npz")
    pl = np.load(base / "plan" / "per_beam.npz")
    sel, shape = pl["ct_voxels"], tuple(pl["ct_shape"])
    if not np.array_equal(sel, of["ct_voxels"]):
        raise RuntimeError("open-field and plan runs use different voxels: rerun both")
    box, inner = crop_box(sel, shape)
    bshape = tuple(s_.stop - s_.start for s_ in box)
    lo = np.array([s_.start for s_ in box])                            # z, y, x
    o_box = geom["origin_xyz"] + lo[::-1] * geom["spacing_xyz"]        # x, y, z of box voxel 0
    s_ct = geom["spacing_xyz"]
    vol = lambda v: to_volume(v, inner, bshape, fill=0.0)             # noqa: E731
    inside = vol(np.ones(len(sel))) > 0

    # 2. shift scan
    print("shift scan, open fields per beam", flush=True)
    res["shift_scan_open_fields"] = []
    for b, g in enumerate(of["gantry"]):
        r = fit_shift(vol(of["portpy_per_beam"][:, b]), vol(of["pyradplan_raw_per_beam"][:, b]))
        r["gantry"] = float(g)
        res["shift_scan_open_fields"].append(r)
        print(f"  gantry {g:5.0f}: best shift zyx {r['best_subvoxel_zyx']} voxels, "
              f"RMS {r['rms_at_zero']:.4f} -> {r['rms_at_best']:.4f}", flush=True)
    D_pp, D_rp = vol(pl["portpy_full"].sum(1)), vol(pl["pyradplan"].sum(1))
    res["shift_scan_plan"] = fit_shift(D_pp, D_rp)
    print(f"  plan: {res['shift_scan_plan']}", flush=True)

    # 3. native grid: PortPy's own samples, pyRadPlan interpolated at their physical positions
    L = portpy_dose_lattice(pdir)
    with h5py.File(pdir / "OptimizationVoxels_Data.h5") as f:
        X = f["voxel_coordinate_XYZ_mm"][:].astype(float)
    to_box = lambda P: [(P[:, 2 - a] - o_box[2 - a]) / s_ct[2 - a] for a in range(3)]   # noqa: E731 (z, y, x)
    cz, cy, cx = to_box(X)
    nearest = tuple(np.rint(c).astype(int) for c in (cz, cy, cx))
    okn = np.all([(n_ >= 0) & (n_ < bshape[a]) for a, n_ in enumerate(nearest)], 0)
    okn[okn] = inside[tuple(n_[okn] for n_ in nearest)]
    pp_nat = pl["portpy_full_native"].sum(1).astype(float)
    rp_nat = map_coordinates(D_rp, [cz, cy, cx], order=1, mode="constant", cval=0.0)
    lut = L["lut_zyx"]
    li = np.argwhere(lut >= 0)
    rows = lut[tuple(li.T)]

    def lat(v):
        a = np.zeros(lut.shape)
        a[tuple(li.T)] = np.where(okn[rows], v[rows], 0.0)
        return a
    sp_nat = tuple(L["step_xyz"][::-1])
    pos = np.full(int(np.prod(bshape)), -1, np.int64)
    pos[inner] = np.arange(len(sel))
    flat_nearest = np.full(len(X), -1, np.int64)
    flat_nearest[okn] = pos[np.ravel_multi_index(tuple(n_[okn] for n_ in nearest), bshape)]
    comp = {}
    for grid, R, E, spc, organ_of in (
            ("ct_grid", D_pp, D_rp, tuple(s_ct[::-1]), None),
            ("native_portpy_centres", lat(pp_nat), lat(rp_nat), sp_nat, flat_nearest)):
        g33, n = gamma_pass_rate(R, E, spc)
        g22, _ = gamma_pass_rate(R, E, spc, dd=0.02, dta_mm=2.0)
        organs = {}
        for key in pl.files:
            if not key.startswith("vox_") or key == "vox_BODY":
                continue
            if organ_of is None:
                p = vol(np.isin(np.arange(len(sel)), pl[key]).astype(float)) > 0.5
                r_, e_ = R[p], E[p]
            else:
                p = okn & np.isin(organ_of, pl[key])
                r_, e_ = pp_nat[p], rp_nat[p]
            if len(r_):
                organs[key[4:]] = {"portpy_mean_gy": round(float(r_.mean()), 2), "pyradplan_mean_gy": round(float(e_.mean()), 2),
                                   "portpy_max_gy": round(float(r_.max()), 2), "pyradplan_max_gy": round(float(e_.max()), 2)}
        comp[grid] = {"gamma_3pct_3mm": round(g33, 4), "gamma_2pct_2mm": round(g22, 4), "points": n, "organs": organs}
        print(f"  {grid:22s} gamma 3/3 {g33:.4f}  2/2 {g22:.4f}", flush=True)
    res["plan_comparison"] = comp

    # 4. cord profiles in physical mm
    cord = vol(np.isin(np.arange(len(sel)), pl["vox_CORD"]).astype(float)) > 0.5
    zc = int(np.argmax(np.where(cord, D_pp, 0).max((1, 2))))
    yy, xx = np.nonzero(cord[zc])
    ctr = np.array([o_box[0] + xx.mean() * s_ct[0], o_box[1] + yy.mean() * s_ct[1], o_box[2] + zc * s_ct[2]])
    res["cord_profiles"] = {"cord_centre_xyz_mm": ctr.round(2).tolist()}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    on_slice = okn & (np.abs(X[:, 2] - ctr[2]) < 0.5 * L["step_xyz"][2])
    for c, (axname, a) in enumerate((("x (left-right)", 0), ("y (anterior-posterior)", 1))):
        b_ = 1 - a                                                     # the other in-plane axis
        line_pos = X[on_slice, b_][np.argmin(np.abs(X[on_slice, b_] - ctr[b_]))]   # PortPy row nearest the centre
        m = on_slice & (np.abs(X[:, b_] - line_pos) < 0.01) & (np.abs(X[:, a] - ctr[a]) < 60)
        order = np.argsort(X[m, a])
        xs, ps = X[m, a][order] - ctr[a], pp_nat[m][order]
        rs_nat = rp_nat[m][order]
        t = np.arange(xs.min(), xs.max(), 0.25)                       # pyRadPlan, continuous
        P = np.zeros((len(t), 3))
        P[:, a], P[:, b_], P[:, 2] = t + ctr[a], line_pos, ctr[2]
        rz, ry, rx = to_box(P)
        rl = map_coordinates(D_rp, [rz, ry, rx], order=1, mode="constant", cval=0.0)
        cl = map_coordinates(cord.astype(float), [rz, ry, rx], order=0) > 0.5
        a0 = ax[0, c]
        if cl.any():
            a0.axvspan(t[cl].min(), t[cl].max(), color="0.88", zorder=0, label="cord")
        a0.plot(t, rl, "C0-", label="pyRadPlan (CT grid, interpolated along the line)")
        a0.plot(xs, ps, "ko", ms=4, label="PortPy (Eclipse) at its dose-voxel centres")
        a0.set_xlabel(f"{axname}, mm from cord centre")
        a0.set_ylabel("dose, Gy (30 fx)")
        a0.set_title(f"plan dose through cord, {axname}, z = {ctr[2]:.1f} mm")
        a0.legend(fontsize=8)
        a1 = ax[1, c]
        a1.plot(xs, rs_nat - ps, "C3-o", ms=3)
        a1.axhline(0, color="k", lw=0.6)
        a1.set_xlabel(f"{axname}, mm from cord centre")
        a1.set_ylabel("pyRadPlan - PortPy at PortPy's centres, Gy")
        levels = ps.max() * np.array([0.2, 0.35, 0.5, 0.65, 0.8])
        res["cord_profiles"][axname] = edge_positions(xs, ps, t, rl, levels)
    fig.suptitle(f"{args.patient}: same plan through both engines, DICOM patient coordinates")
    fig.tight_layout()
    fig.savefig(out / "cord_profiles.png", dpi=110)
    plt.close(fig)
    (out / "spatial_check.json").write_text(json.dumps(res, indent=1))
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
