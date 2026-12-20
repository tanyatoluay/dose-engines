"""OpenTPS (CCC) vs PortPy (Eclipse) and pyRadPlan, on the same DICOM CT voxels and the same beamlets.

    .venv/bin/python scripts/opentps_compare.py --patient Lung_Patient_51 --alignment   # geometry check, one beam
    .venv/bin/python scripts/opentps_compare.py --patient Lung_Patient_51               # open fields + plan

Needs data/opentps/<patient>/[alignment_]A_ccc_G<gantry>.npz from scripts/opentps_ccc_dose.py (OpenTPS venv).

--alignment: an L-shaped fluence (PortPy beamlets with x > 0 or y > 0 open) through PortPy's
inf_matrix_full and through CCC on the symmetric lattice, for every BEV axis sign and for a shift of
one beamlet in x or y. Lowest RMS = the geometry to use.

Default: as compare_dose_matrices.py / ct_grid_plan.py --portpy-lattice, with CCC in place of
pyRadPlan: open fields (every PortPy beamlet at weight 1 in both) -> one global scale k; then the
same plan as the Dec 8 run (its PortPy beamlet weights, results/ct_grid/<patient>/plan_lattice)
through CCC, gamma per organ, organ metrics (parallel = mean, serial = Dmax, target = D95, +-1 Gy),
and pyRadPlan beside it. No correction is applied to CCC (no attenuation tuning, no same-support).
Writes results/ct_grid/<patient>/opentps/. Research use only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import compare_dose_matrices as C  # noqa: E402
from ct_grid_plan import gamma_map  # noqa: E402
from rt_agent.dicom.ct_grid import (crop_box, dicom_ct_geometry, portpy_masks_on_ct,  # noqa: E402
                                    portpy_on_dicom_grid, to_volume)
from rt_agent.dicom.validate import gamma_pass_rate  # noqa: E402

ORGANS = ["PTV", "GTV", "CORD", "ESOPHAGUS", "HEART", "LUNG_L", "LUNG_R", "LUNGS_NOT_GTV"]
JUDGED = {"PTV": "D95", "GTV": "D95", "CORD": "Dmax", "ESOPHAGUS": "Dmax", "HEART": "mean",
          "LUNG_L": "mean", "LUNG_R": "mean", "LUNGS_NOT_GTV": "mean"}
LABEL = {"PTV": "PTV", "GTV": "GTV", "CORD": "Spinal cord", "ESOPHAGUS": "Oesophagus", "HEART": "Heart",
         "LUNG_L": "Lung L", "LUNG_R": "Lung R", "LUNGS_NOT_GTV": "Lungs - GTV"}


def metric(v, m):
    """Same definitions as the Dec 1 / Dec 8 analysis (random_slices.dvh_metrics)."""
    if not len(v):
        return float("nan")
    s = np.sort(v)[::-1]
    if m == "mean":
        return float(s.mean())
    if m == "Dmax":
        return float(s[0])
    return float(s[min(len(s) - 1, int(np.ceil(95 / 100 * len(s))) - 1)])        # D95


def load_inputs(P):
    pdir, ddir, mdir = ROOT / "data" / "data" / P, ROOT / "data" / "dicom" / P, ROOT / "data" / "matrices" / P
    geom = dicom_ct_geometry(ddir)
    cm = portpy_on_dicom_grid(pdir, geom)
    inp = np.load(ROOT / "data" / "opentps" / P / "inputs.npz")
    if not np.array_equal(inp["ct_voxels"], cm["ct_voxels"]):
        raise RuntimeError("OpenTPS inputs were made for other comparison voxels: rerun opentps_prepare.py")
    with h5py.File(mdir / "A_portpy.h5") as f:
        names = ["beam_id", "gantry_deg", "local_id", "x_mm", "y_mm", "width_mm", "height_mm"]
        tab = np.column_stack([f[f"beamlets/{n}"][:] for n in names])
    return pdir, geom, cm, tab


def beam_rows(tab, g):
    r = np.flatnonzero(np.abs(tab[:, 1] - g) < 0.5)
    return r[np.argsort(tab[r, 2])]                             # beam-local order (local_id)


def fit(ev, ref, frac=0.2):
    m = ref > frac * ref.max()
    k = float((ev[m] * ref[m]).sum() / (ev[m] ** 2).sum())
    return k, float(np.sqrt(((k * ev[m] - ref[m]) ** 2).mean()) / ref.max())


def alignment(P, gantry):
    pdir, geom, cm, tab = load_inputs(P)
    sel, W, shape = cm["ct_voxels"], cm["W"], cm["shape_zyx"]
    odir = ROOT / "data" / "opentps" / P
    A = sp.load_npz(odir / f"alignment_A_ccc_G{gantry:.0f}.npz").tocsc()
    meta = json.loads((odir / f"alignment_A_ccc_G{gantry:.0f}.json").read_text())
    lat = np.asarray(meta["positions_mm"])
    wmm, hmm = meta["beamlet_mm"]
    rows = beam_rows(tab, gantry)
    x, y = tab[rows, 3], tab[rows, 4]
    w = ((x > 0) | (y > 0)).astype(float)
    ref = np.asarray(W @ C.full_matrix_dose(pdir, int(tab[rows[0], 0]), w)).ravel()
    box, inner = crop_box(sel, shape)
    bshape = tuple(s_.stop - s_.start for s_ in box)
    sp_zyx = np.asarray(geom["spacing_xyz"], float)[::-1]
    R = to_volume(ref, inner, bshape, fill=0.0)
    key = {(round(px, 3), round(py, 3)): n for n, (px, py) in enumerate(lat)}
    res = []
    for flip in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        for shift in [(0, 0), (-wmm, 0), (wmm, 0), (0, -hmm), (0, hmm)]:
            if shift != (0, 0) and flip != (1, 1) and res and min(res, key=lambda r: r["relative_rms"])["flip"] != list(flip):
                continue
            wc = np.zeros(len(lat))
            for xi, yi, wi in zip(x, y, w):
                wc[key[(round(flip[0] * xi + shift[0], 3), round(flip[1] * yi + shift[1], 3))]] = wi
            ev = np.asarray(A @ wc).ravel()
            k, rms = fit(ev, ref)
            g33, _ = gamma_pass_rate(R, to_volume(k * ev, inner, bshape, fill=0.0), sp_zyx)
            r = {"flip": list(flip), "shift_mm": list(shift), "scale": round(k, 4), "relative_rms": round(rms, 4),
                 "gamma_3pct_3mm": round(float(g33), 4)}
            print(json.dumps(r), flush=True)
            res.append(r)
    out = ROOT / "results" / "ct_grid" / P / "opentps"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"alignment_G{gantry:.0f}.json").write_text(json.dumps(
        {"patient": P, "gantry": gantry, "fluence": "L shape: x>0 or y>0 open (PortPy BEV)", "results": res}, indent=1))
    best = min(res, key=lambda r: r["relative_rms"])
    print("best:", best)


def full_comparison(P, calibration="portpy"):
    t0 = time.perf_counter()
    pdir, geom, cm, tab = load_inputs(P)
    sel, W, shape = cm["ct_voxels"], cm["W"], cm["shape_zyx"]
    sfx = {"portpy": "_portpy_density", "opentps": "", "tuned": "_tuned", "lung": "_tuned_lung"}[calibration]
    odir = ROOT / "data" / "opentps" / P / {"portpy": "portpy_density", "opentps": "", "tuned": "portpy_density/tuned", "lung": "portpy_density/tuned_lung"}[calibration]
    base = ROOT / "results" / "ct_grid" / P
    out = base / ("opentps" + sfx)
    out.mkdir(parents=True, exist_ok=True)
    plan = np.load(base / "plan_lattice" / "per_beam.npz")
    plan_json = json.loads((base / "plan_lattice" / "plan.json").read_text())
    gantry = plan["gantry"]
    nfx = int(plan_json["n_fractions"])
    k_rp = float(plan_json["k"])
    w_pp = plan["fluence_portpy"]
    masks = portpy_masks_on_ct(pdir, sel)
    with h5py.File(pdir / "CT_Data.h5") as f:
        hu = f["ct_hu_3d"][:].ravel()[sel].astype(float)
    box, inner = crop_box(sel, shape)
    bshape = tuple(s_.stop - s_.start for s_ in box)
    sp_zyx = np.asarray(geom["spacing_xyz"], float)[::-1]
    vol = lambda v: to_volume(v, inner, bshape, fill=0.0)  # noqa: E731

    n = len(sel)
    O_pp, O_cc = (np.zeros((n, len(gantry)), np.float32) for _ in range(2))      # open fields
    P_cc = np.zeros((n, len(gantry)), np.float32)                                 # plan, raw CCC units
    flips = set()
    for b, g in enumerate(gantry):
        rows = beam_rows(tab, g)
        A = sp.load_npz(odir / f"A_ccc_G{g:.0f}.npz").tocsc()
        meta = json.loads((odir / f"A_ccc_G{g:.0f}.json").read_text())
        flips.add(tuple(meta["flip"]))
        if A.shape[1] != len(rows):
            raise RuntimeError(f"G{g:.0f}: CCC has {A.shape[1]} beamlets, PortPy {len(rows)}")
        O_pp[:, b] = np.asarray(W @ C.full_matrix_dose(pdir, int(tab[rows[0], 0]), np.ones(len(rows)))).ravel()
        O_cc[:, b] = np.asarray(A @ np.ones(len(rows))).ravel()
        P_cc[:, b] = np.asarray(A @ w_pp[rows]).ravel()
        print(f"  G{g:.0f} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    if len(flips) != 1:
        raise RuntimeError(f"beams computed with different flips: {flips}")

    # open fields: one global k (PortPy units per CCC unit), per-beam scale and gamma, tissue ratios
    ref_t, ev_t = O_pp.sum(1).astype(float), O_cc.sum(1).astype(float)
    k, rms = fit(ev_t, ref_t)
    per_beam = []
    for b, g in enumerate(gantry):
        kb, _ = fit(O_cc[:, b].astype(float), O_pp[:, b].astype(float))
        gb, _ = gamma_pass_rate(vol(O_pp[:, b]), vol(k * O_cc[:, b]), sp_zyx)
        per_beam.append({"gantry": float(g), "scale_rel_to_global": round(kb / k, 4), "gamma_3pct_3mm": round(float(gb), 4)})
        print(f"  open field G{g:.0f}: scale/global {kb / k:.4f}, gamma 3%/3mm {gb:.4f}", flush=True)
    g33, npts = gamma_pass_rate(vol(ref_t), vol(k * ev_t), sp_zyx)
    g22, _ = gamma_pass_rate(vol(ref_t), vol(k * ev_t), sp_zyx, dd=0.02, dta_mm=2.0)
    hi = ref_t > 0.5 * ref_t.max()
    tissue = {nm: round(float(np.mean(k * ev_t[hi & t] / ref_t[hi & t])), 4) if (hi & t).any() else None
              for nm, t in [("lung", hu < -500), ("soft_tissue", (hu >= -500) & (hu < 300)), ("bone", hu >= 300)]}
    open_res = {"k_portpy_per_ccc": k, "relative_rms_above_20pct": round(rms, 4), "gamma_3pct_3mm": round(float(g33), 4),
                "gamma_2pct_2mm": round(float(g22), 4), "gamma_points": int(npts),
                "ratio_ccc_over_portpy_by_tissue_above_50pct": tissue, "per_beam": per_beam}
    print(json.dumps({kk: v for kk, v in open_res.items() if kk != "per_beam"}, indent=1), flush=True)

    # plan: same PortPy beamlet weights; everything in Gy (whole treatment) in our units (PortPy / k_rp)
    D_pp = plan["portpy_full"].astype(float).sum(1)                      # already / k_rp * nfx
    D_rp = plan["pyradplan"].astype(float).sum(1)
    D_cc = (k / k_rp) * nfx * P_cc.astype(float).sum(1)                 # CCC -> PortPy units -> our Gy
    gam = {}
    pos = np.full(int(np.prod(bshape)), -1, np.int64)
    pos[inner] = np.arange(n)
    for crit, (dd, dta) in {"3pct_3mm": (0.03, 3.0), "2pct_2mm": (0.02, 2.0)}.items():
        pts, gv = gamma_map(vol(D_pp), vol(D_cc), sp_zyx, dd=dd, dta_mm=dta)
        pidx = pos[np.ravel_multi_index(tuple(pts.T), bshape)]
        per = {o: (round(float((gv[np.isin(pidx, masks[o])] <= 1).mean()), 4) if np.isin(pidx, masks.get(o, [])).any() else None)
               for o in ORGANS if o in masks}
        gam[crit] = {"pass": round(float((gv <= 1).mean()), 4), "points": int(len(gv)), "per_organ": per}
        print(f"  plan gamma {crit}: {gam[crit]['pass']:.4f}", flush=True)
    organs = {}
    for o in ORGANS:
        v = masks.get(o, np.array([], int))
        if not len(v):
            continue
        m = JUDGED[o]
        a_, r_, c_ = metric(D_pp[v], m), metric(D_rp[v], m), metric(D_cc[v], m)
        organs[o] = {"judged": m, "voxels": int(len(v)), "portpy": a_, "pyradplan": r_, "opentps": c_,
                     "opentps_minus_portpy": c_ - a_, "pyradplan_minus_portpy": r_ - a_,
                     "opentps_pass": bool(abs(c_ - a_) <= 1.0), "pyradplan_pass": bool(abs(r_ - a_) <= 1.0)}
    meta0 = json.loads((odir / f"A_ccc_G{gantry[0]:.0f}.json").read_text())
    res = {"patient": P, "calibration": meta0.get("calibration"), "engine_settings": meta0.get("engine_settings", {}),
           "spectrum": meta0.get("spectrum"), "engine_binary": meta0.get("engine"),
           "engine": "OpenTPS collapsed-cone convolution (CCC_DoseEngine, built from source), "
           "PortPy's beamlets as rectangular CCC beamlets", "flip": list(flips.pop()),
           "grid": "DICOM CT voxels", "n_voxels": int(n), "n_fractions": nfx,
           "units": "Gy whole treatment, PortPy scaled by the pyRadPlan k of the Dec 8 run; CCC by k_portpy_per_ccc then the same",
           "open_fields": open_res, "plan_gamma": gam, "organs": organs,
           "pyradplan_plan_gamma": plan_json["gamma_plan"]}
    (out / "opentps_vs_portpy.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(out / "plan_doses.npz", portpy=D_pp.astype(np.float32), pyradplan=D_rp.astype(np.float32),
                        opentps=D_cc.astype(np.float32), opentps_per_beam=((k / k_rp) * nfx * P_cc).astype(np.float32),
                        open_portpy=O_pp, open_opentps=O_cc, k=k, ct_voxels=sel, ct_shape=np.asarray(shape),
                        **{f"vox_{o}": masks[o] for o in ORGANS if o in masks})
    # the same files as ct_grid_plan.py / compare_dose_matrices.py write, with OpenTPS in the evaluated
    # slot, so the meeting analysis (update meeting/Dec 8/...) reads them unchanged; pyRadPlan kept beside
    pl = {kk: plan[kk] for kk in plan.files}
    pl["pyradplan_engine"] = pl["pyradplan"]
    pl["pyradplan"] = ((k / k_rp) * nfx * P_cc).astype(np.float32)
    pdir_o = base / ("plan_opentps" + sfx)
    pdir_o.mkdir(exist_ok=True)
    np.savez_compressed(pdir_o / "per_beam.npz", **pl)
    pj = {**plan_json, "engine": "OpenTPS CCC", "gamma_plan": gam, "k_opentps_per_portpy": 1 / k,
          "plan": plan_json["plan"] + "; dose by OpenTPS CCC on PortPy's beamlets (same weights)"}
    (pdir_o / "plan.json").write_text(json.dumps(pj, indent=1, default=float))
    oj = json.loads((base / "open_fields_lattice" / "comparison_ct_grid.json").read_text())
    oj.update({"engine": "OpenTPS CCC", "global_scale_portpy_per_engine": k, "flip_xy": res["flip"],
               "total": {"relative_rms_above_20pct": open_res["relative_rms_above_20pct"],
                         "gamma_3pct_3mm": open_res["gamma_3pct_3mm"], "gamma_2pct_2mm": open_res["gamma_2pct_2mm"],
                         "gamma_points": open_res["gamma_points"],
                         "ratio_pyradplan_over_portpy_by_tissue_above_50pct": tissue},
               "per_beam": [{**pb, "scale": None, "common_over_portpy_footprint": 1.0,
                             "common_over_pyradplan_footprint": 1.0} for pb in per_beam]})
    odir_o = base / ("open_fields_opentps" + sfx)
    odir_o.mkdir(exist_ok=True)
    (odir_o / "comparison_ct_grid.json").write_text(json.dumps(oj, indent=1, default=float))
    print(f"\n{'Organ':12s} {'metric':5s} {'PortPy':>8s} {'OpenTPS':>8s} {'diff':>7s} | {'pyRadPlan':>9s} {'diff':>7s}")
    for o, r in organs.items():
        print(f"{LABEL[o]:12s} {r['judged']:5s} {r['portpy']:8.2f} {r['opentps']:8.2f} {r['opentps_minus_portpy']:+7.2f} | "
              f"{r['pyradplan']:9.2f} {r['pyradplan_minus_portpy']:+7.2f}")
    print(f"-> {out} ({time.perf_counter() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_51")
    ap.add_argument("--alignment", action="store_true")
    ap.add_argument("--beam", type=float, default=180.0)
    ap.add_argument("--calibration", choices=["portpy", "opentps", "tuned", "lung"], default="portpy",
                    help="which CCC matrices: PortPy's HU -> density (default), OpenTPS's default calibration, or the "
                         "beam model tuned to PortPy's open fields (scripts/opentps_tune.py; data/opentps/<P>/portpy_density/tuned); lung = tuned plus a lung density exponent "
                         "for the sideways kernel path (portpy_density/tuned_lung)")
    a = ap.parse_args()
    if a.alignment:
        alignment(a.patient, a.beam)
    else:
        full_comparison(a.patient, a.calibration)


if __name__ == "__main__":
    main()
