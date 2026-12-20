"""Plan comparison with both engines on the SAME voxels (the CT voxels), 1-1.

    .venv/bin/python scripts/compare_dose_matrices.py --patient Lung_Patient_101   # first: matrices + k
    .venv/bin/python scripts/ct_grid_plan.py --patient Lung_Patient_101

1. Plan: the protocol's default objective weights, optimised with the DICOM backend on the
   5 mm pyRadPlan matrix that compare_dose_matrices.py built (couch ignored).
2. PortPy beamlet intensities from the same fluence map (each 5 x 5 mm bixel painted with its
   intensity, averaged over each 2.5 x 5 mm PortPy beamlet).
3. Dose of that plan, per beam, on the CT voxels (0.98 x 0.98 x 3 mm) inside PortPy's calculation
   box (see rt_agent/dicom/ct_grid.py):
     PortPy     placed by physical position: each DICOM CT voxel centre gets PortPy's dose
                interpolated (trilinear) from PortPy's dose-voxel centres (voxel_coordinate_XYZ_mm),
                full and sparse matrix, divided by k (see ct_grid.portpy_on_dicom_grid)
     pyRadPlan  dose computed on the CT grid itself (no resampling), one beam at a time, with the
                same corrections as the open-field run (attenuation, same support, couch)
     organs     PortPy's own structure masks, the same voxels for both
4. Gamma of the total dose, overall and per organ.

k (PortPy units per pyRadPlan unit) and the corrections are read from the open-field run,
results/ct_grid/<patient>/open_fields/comparison_ct_grid.json. Writes
results/ct_grid/<patient>/plan/{per_beam.npz, plan.json}. Research use only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import compare_dose_matrices as C  # noqa: E402
from rt_agent.dicom.ct_grid import (PyRadPlanCTGrid, crop_box, dicom_ct_geometry, portpy_masks_on_ct,  # noqa: E402
                                    portpy_on_dicom_grid,
                                    same_support, to_volume)

ORGANS = ["PTV", "GTV", "CORD", "ESOPHAGUS", "HEART", "LUNG_L", "LUNG_R", "LUNGS_NOT_GTV", "BODY"]


def backend(patient: str, rp_h5: Path, dicom_dir: Path):
    """DICOM backend planning on the given 5 mm pyRadPlan matrix (no recomputation)."""
    from rt_agent.backends.dicom_backend import DicomBackend
    cache = rp_h5.parent / "plan_cache"
    cache.mkdir(exist_ok=True)
    link = cache / f"{patient}.h5"
    if not link.exists():
        os.symlink(rp_h5, link)
    with h5py.File(rp_h5) as h:
        eng = json.loads(h.attrs["settings"])          # the matrix's own settings -> cache hit
    cfg = json.loads((ROOT / "config" / "dicom_lung.json").read_text())["dicom"]
    return DicomBackend(patient, dicom_dir=str(dicom_dir), cache_dir=str(cache),
                        protocol=str(ROOT / cfg["protocol"]), dose_engine=eng, solver=cfg["solver"],
                        progress=lambda m: print(" ", m, flush=True))


def portpy_weights(be, F, tab, gantry):
    """PortPy beamlet intensities: mean of the pyRadPlan fluence map (each 5 x 5 mm bixel painted
    with its intensity) over each 2.5 x 5 mm PortPy beamlet. """
    w_all = np.zeros(len(tab))
    for b, g in enumerate(gantry):
        sel_pp = np.flatnonzero(np.abs(tab[:, 1] - g) < 0.5)
        sel_rp = np.flatnonzero(be.beam_index == b)
        n = len(sel_rp)
        pr = tuple(tab[sel_pp, c] for c in (3, 4, 5, 6))
        rr = (be.bev_xz[sel_rp, 0].astype(float), be.bev_xz[sel_rp, 1].astype(float),
              np.full(n, be.bixel_width), np.full(n, be.bixel_width))
        R = C._Raster([pr, rr])
        img = np.zeros((R.ny, R.nx))
        for (u, v_, w_, h_), val in zip(zip(*rr), F[sel_rp]):
            i0, i1 = int(round((u - w_ / 2 - R.x0) / R.res)), int(round((u + w_ / 2 - R.x0) / R.res))
            j0, j1 = int(round((v_ - h_ / 2 - R.y0) / R.res)), int(round((v_ + h_ / 2 - R.y0) / R.res))
            img[j0:j1, i0:i1] = val
        f = (np.arange(10) + 0.5) / 10 - 0.5
        ox, oy = np.meshgrid(f, f)
        px = pr[0][:, None] + ox.ravel()[None] * pr[2][:, None]
        py = pr[1][:, None] + oy.ravel()[None] * pr[3][:, None]
        ii = np.clip(np.floor((px - R.x0) / R.res).astype(int), 0, R.nx - 1)
        jj = np.clip(np.floor((py - R.y0) / R.res).astype(int), 0, R.ny - 1)
        w_all[sel_pp] = img[jj, ii].mean(1)
    return w_all


def gamma_map(ref, ev, spacing_zyx, dd=0.03, dta_mm=3.0, cutoff=0.10, step_mm=1.0):
    """Same global gamma as rt_agent.dicom.validate.gamma_pass_rate, but returns the gamma
    value of every evaluated point (for per-organ pass rates)."""
    dmax = float(ref.max())
    pts = np.argwhere(ref > cutoff * dmax)
    rv = ref[tuple(pts.T)]
    sp_ = np.asarray(spacing_zyx, float)
    r = np.arange(-dta_mm, dta_mm + 1e-6, step_mm)
    shifts = np.array([(a, b, c) for a in r for b in r for c in r if a * a + b * b + c * c <= dta_mm ** 2])
    best = np.full(len(pts), np.inf)
    for s in shifts:
        e = map_coordinates(ev, (pts + s / sp_).T, order=1, mode="nearest")
        best = np.minimum(best, ((e - rv) / (dd * dmax)) ** 2 + (s ** 2).sum() / dta_mm ** 2)
    return pts, np.sqrt(best)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_101")
    ap.add_argument("--matrix-dir", default="data/matrices")
    ap.add_argument("--out", default=None, help="default: results/ct_grid/<patient>")
    ap.add_argument("--portpy-lattice", action="store_true",
                    help="pyRadPlan's rays on PortPy's beamlet lattice: the PortPy beamlet weights go into "
                         "both engines unchanged (reads open_fields_lattice/, writes plan_lattice/)")
    a = ap.parse_args()
    P = a.patient
    PDIR, DDIR, MAT = ROOT / "data" / "data" / P, ROOT / "data" / "dicom" / P, ROOT / a.matrix_dir / P
    BASE = Path(a.out or ROOT / "results" / "ct_grid" / P)
    lat = a.portpy_lattice
    OUT = BASE / ("plan_lattice" if lat else "plan")
    OUT.mkdir(parents=True, exist_ok=True)
    open_cmp = json.loads((BASE / ("open_fields_lattice" if lat else "open_fields") / "comparison_ct_grid.json").read_text())
    k = float(open_cmp["global_scale_portpy_per_pyradplan"])
    att, match = open_cmp.get("attenuation_m_per_mm"), bool(open_cmp.get("match_support"))
    couch_ignored = bool(open_cmp.get("ignore_outside_densities"))
    rp_h5 = Path(open_cmp["pyradplan_file"])
    print(f"{P}: k = {k:.4f}, attenuation m = {att}, same support = {match}, couch ignored = {couch_ignored}", flush=True)
    t0 = time.perf_counter()
    be = backend(P, rp_h5, DDIR)
    res = be.solve({o.id: o.weight for o in be.objectives()})
    print("solve:", res.status, res.message, flush=True)
    x, nfx = res.handle["x"], be.n_fx
    with h5py.File(be.h5_path) as h:
        norm = float(h["dij"].attrs["normalization"])
        gantry = h["beams/gantry_deg"][:]
        rx = float(h.attrs["prescription_gy"])
    F = x * norm                                            # raw pyRadPlan beamlet weights

    with h5py.File(MAT / "A_portpy.h5") as f:
        names = ["beam_id", "gantry_deg", "local_id", "x_mm", "y_mm", "width_mm", "height_mm"]
        tab = np.column_stack([f[f"beamlets/{n}"][:] for n in names])
        A_sparse = sp.csc_matrix((f["dij/data"][:], f["dij/indices"][:], f["dij/indptr"][:]),
                                 shape=tuple(f["dij"].attrs["shape"]))
    geom = dicom_ct_geometry(DDIR)                              # DICOM = reference frame
    cm = portpy_on_dicom_grid(PDIR, geom)                       # PortPy placed by physical position
    sel, W, ct_shape = cm["ct_voxels"], cm["W"], cm["shape_zyx"]
    ct_origin, ct_res = geom["origin_xyz"], geom["spacing_xyz"]
    masks = portpy_masks_on_ct(PDIR, sel)
    w_pp = portpy_weights(be, F, tab, gantry)

    with h5py.File(be.h5_path) as h:
        engine_opts = json.loads(h.attrs["settings"])               # the settings of the plan's matrix
    fwd = PyRadPlanCTGrid(DDIR, engine_opts, sel, ignore_outside_densities=couch_ignored, check_h5=be.h5_path,
                          progress=lambda m: print(m, flush=True), attenuation_m=att,
                          **({"portpy_beamlets": tab, "flip": tuple(open_cmp["flip_xy"])} if lat else {}))
    n = len(sel)
    D_rp, D_pp, D_sp = (np.zeros((n, len(gantry)), np.float32) for _ in range(3))
    D_pp_native = np.zeros((W.shape[1], len(gantry)), np.float32)      # PortPy on its own dose voxels
    for b, g in enumerate(gantry):
        sel_pp = np.flatnonzero(np.abs(tab[:, 1] - g) < 0.5)
        sel_rp = np.flatnonzero(be.beam_index == b)
        bid = int(tab[sel_pp[0], 0])
        wl = np.zeros(len(sel_pp))
        wl[tab[sel_pp, 2].astype(int)] = w_pp[sel_pp]          # beam-local beamlet order
        d_full = C.full_matrix_dose(PDIR, bid, wl)
        wb = np.zeros(len(tab))
        wb[sel_pp] = w_pp[sel_pp]
        d_sparse = np.asarray(A_sparse @ wb).ravel()
        D_pp_native[:, b] = d_full / k * nfx
        D_pp[:, b] = (W @ d_full) / k * nfx                     # PortPy, our Gy, total
        D_sp[:, b] = (W @ d_sparse) / k * nfx
        D_rp[:, b] = fwd.beam_dose(b, wl if lat else F[sel_rp]) * nfx   # pyRadPlan on the CT grid, total
        print(f"  beam {g:.0f} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    D_rp_all = D_rp
    if match:                                                   # only where PortPy has dose
        D_rp = same_support(D_rp_all, D_pp)

    # gamma of the total plan dose on the CT grid, overall and per organ
    box, inner = crop_box(sel, ct_shape)
    bshape = tuple(s_.stop - s_.start for s_ in box)
    ref = to_volume(D_pp.sum(1), inner, bshape, fill=0.0)
    ev = to_volume(D_rp.sum(1), inner, bshape, fill=0.0)
    spacing_zyx = np.asarray(ct_res, float)[::-1]
    gamma = {}
    pos = np.full(int(np.prod(bshape)), -1, np.int64)
    pos[inner] = np.arange(n)
    for crit, (dd, dta) in {"3pct_3mm": (0.03, 3.0), "2pct_2mm": (0.02, 2.0)}.items():
        pts, gv = gamma_map(ref, ev, spacing_zyx, dd=dd, dta_mm=dta)
        pidx = pos[np.ravel_multi_index(tuple(pts.T), bshape)]
        per = {}
        for o in ORGANS:
            if o == "BODY":
                continue
            m = np.isin(pidx, masks.get(o, np.array([], int)))
            per[o] = {"pass": round(float((gv[m] <= 1).mean()), 4) if m.any() else None,
                      "points_above_cutoff": int(m.sum()), "organ_voxels": int(len(masks.get(o, [])))}
        gamma[crit] = {"pass": round(float((gv <= 1).mean()), 4), "points": int(len(gv)), "per_organ": per}
        print(f"  plan gamma {crit}: {gamma[crit]['pass']:.4f} ({len(gv)} points)", flush=True)

    out = {"patient": P, "grid": "CT voxels", "voxel_size_xyz_mm": [float(v) for v in ct_res],
           "n_voxels": int(n), "k": k, "n_fractions": int(nfx), "prescription_gy": rx,
           "attenuation_m_per_mm": att, "match_support": match, "ignore_outside_densities": couch_ignored,
           "plan": "default protocol weights, optimised on the 5 mm pyRadPlan matrix; dose recomputed on the CT grid",
           "pyradplan_beamlets": ("PortPy's lattice, PortPy's beamlet weights (no regridding)" if lat
                                  else "pyRadPlan's 5 mm grid, its own weights"),
           "plan_solve": {"status": str(res.status), "message": str(res.message)},
           "gamma_plan": gamma, "open_fields": {"total": open_cmp["total"], "per_beam": open_cmp["per_beam"]}}
    (OUT / "plan.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(OUT / "per_beam.npz", gantry=gantry, pyradplan=D_rp, portpy_full=D_pp, portpy_full_native=D_pp_native,
                        portpy_sparse=D_sp, **({"pyradplan_all_voxels": D_rp_all} if match else {}),
                        ct_voxels=sel, ct_shape=np.asarray(ct_shape),
                        origin=np.asarray(ct_origin, float), spacing=np.asarray(ct_res, float),
                        fluence_pyradplan=F, pyradplan_beam_index=np.asarray(be.beam_index),
                        pyradplan_bev_xz_mm=np.asarray(be.bev_xz, float), pyradplan_bixel_mm=float(be.bixel_width),
                        fluence_portpy=w_pp, portpy_beamlets=tab,          # beam_id, gantry, local_id, x, y, w, h (mm)
                        **{f"vox_{o}": masks[o] for o in ORGANS if o in masks})
    print(json.dumps(gamma, indent=1), f"\ndone in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
