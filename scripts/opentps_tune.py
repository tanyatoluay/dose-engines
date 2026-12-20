"""Tune OpenTPS's CCC beam model to PortPy's (Eclipse AAA) open fields.

    .venv/bin/python scripts/opentps_tune.py --patient Lung_Patient_51 eval tune/default tune/untrunc
    .venv/bin/python scripts/opentps_tune.py --patient Lung_Patient_51 fit-spectrum --basis tune/E0 tune/E1 ... --out model.json

Open fields = every PortPy beamlet of a beam at weight 1, in both engines, on the DICOM CT voxels
(PortPy's inf_matrix_full placed by physical position). CCC open fields come from
scripts/opentps_ccc_dose.py --open-only --tag <run> (data/opentps/<patient>/portpy_density/<run>/O_ccc_G<g>.npy).

eval          for each run: one global scale k on the beams it has (voxels > 20 % of max), relative RMS,
              and CCC / PortPy by tissue (voxels > 50 % of max; lung HU < -500, soft tissue, bone HU >= 300)
fit-spectrum  each basis run is the engine with ONE energy group switched on (the rest of the spectrum 0);
              non-negative weights per group minimising the relative error on voxels > 20 % of max.
              The engine itself mixes energies through one polyenergetic kernel, so the fitted spectrum
              must be rerun in the engine to check it (it is not exactly the weighted sum).
Research use only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import compare_dose_matrices as C  # noqa: E402
from opentps_compare import beam_rows, load_inputs  # noqa: E402

TISSUES = {"lung": lambda hu: hu < -500, "soft_tissue": lambda hu: (hu >= -500) & (hu < 300), "bone": lambda hu: hu >= 300}


def portpy_open(P):
    out = ROOT / "results" / "ct_grid" / P / "opentps_tuning"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "portpy_open.npz"
    if f.exists():
        return dict(np.load(f))
    pdir, geom, cm, tab = load_inputs(P)
    sel, W = cm["ct_voxels"], cm["W"]
    inp = np.load(ROOT / "data" / "opentps" / P / "inputs.npz")
    gantry = inp["gantry_deg"].astype(float)
    O = np.zeros((len(sel), len(gantry)), np.float32)
    for b, g in enumerate(gantry):
        rows = beam_rows(tab, g)
        O[:, b] = np.asarray(W @ C.full_matrix_dose(pdir, int(tab[rows[0], 0]), np.ones(len(rows)))).ravel()
        print(f"  PortPy open field G{g:.0f}", flush=True)
    with h5py.File(pdir / "CT_Data.h5") as h:
        hu = h["ct_hu_3d"][:].ravel()[sel].astype(np.float32)
    np.savez_compressed(f, O=O, gantry=gantry, hu=hu)
    return dict(np.load(f))


def load_run(P, run, gantry):
    d = ROOT / "data" / "opentps" / P / "portpy_density" / run
    cols = {}
    for b, g in enumerate(gantry):
        f = d / f"O_ccc_G{g:.0f}.npy"
        if f.exists():
            cols[b] = np.load(f).astype(np.float64)
    return cols


def score(ev, ref, hu):
    """ev, ref: summed open fields (same beams). One global k, RMS above 20 %, tissue ratios above 50 %."""
    m = ref > 0.2 * ref.max()
    k = float((ev[m] * ref[m]).sum() / (ev[m] ** 2).sum())
    rms = float(np.sqrt(((k * ev[m] - ref[m]) ** 2).mean()) / ref.max())
    hi = ref > 0.5 * ref.max()
    tis = {nm: round(float(np.mean(k * ev[hi & t(hu)] / ref[hi & t(hu)])), 4) for nm, t in TISSUES.items()
           if (hi & t(hu)).any()}
    # lung at the field edge (20-80 % of max): where the PTV's coldest voxels are
    edge = (ref > 0.2 * ref.max()) & (ref < 0.8 * ref.max()) & TISSUES["lung"](hu)
    if edge.any():
        tis["lung_edge_20_80pct"] = round(float(np.mean(k * ev[edge] / ref[edge])), 4)
    # relative error above 20 % (what the spectrum fit minimises)
    rel = float(np.sqrt(np.mean(((k * ev[m] - ref[m]) / ref[m]) ** 2)))
    return {"k": k, "relative_rms_above_20pct": round(rms, 4), "relative_error_rms_above_20pct": round(rel, 4),
            "ratio_by_tissue_above_50pct": tis}


def cmd_eval(P, runs):
    pp = portpy_open(P)
    res = {}
    for run in runs:
        cols = load_run(P, run, pp["gantry"])
        if not cols:
            print(f"{run}: no open fields")
            continue
        bs = sorted(cols)
        ev = sum(cols[b] for b in bs)
        ref = pp["O"][:, bs].sum(1).astype(np.float64)
        r = score(ev, ref, pp["hu"])
        r["beams"] = [float(pp["gantry"][b]) for b in bs]
        r["per_beam_ratio_by_tissue"] = {f"G{pp['gantry'][b]:.0f}": score(cols[b], pp["O"][:, b].astype(np.float64),
                                                                          pp["hu"])["ratio_by_tissue_above_50pct"]
                                         for b in bs}
        res[run] = r
        print(run, json.dumps(r), flush=True)
    return res


def cmd_fit(P, basis, out, energies_per_group):
    pp = portpy_open(P)
    cols = [load_run(P, run, pp["gantry"]) for run in basis]
    bs = sorted(set.intersection(*[set(c) for c in cols]))
    ref = pp["O"][:, bs].sum(1).astype(np.float64)
    X = np.column_stack([sum(c[b] for b in bs) for c in cols])
    m = ref > 0.2 * ref.max()
    # relative error: rows scaled by 1 / ref; each group's dose per unit group fluence
    A = X[m] / ref[m, None]
    sc = A.max(0)
    w, _ = nnls(A / sc, np.ones(m.sum()))
    w = w / sc
    ev = X @ w
    r = score(ev, ref, pp["hu"])
    print("fitted group weights:", np.round(w / w.max(), 4).tolist())
    print("weighted-sum open fields:", json.dumps(r))
    # back to the engine's 14 bins. Each basis run used the default spectrum's shape inside its group.
    # The engine scales terma by (Kc/T) / (Kc0/T0) (beam hardening, Hoban 1994), so a run's dose is
    # c_g = T0_g / Kc0_g times a part linear in fluence: the group fluence is w_g * c_g (up to one constant).
    kd = ROOT / "external" / "opentps" / "opentps_core" / "opentps" / "core" / "processing" / "doseCalculation" / "photons" / "Kernels_differentFluence"
    E, mu, muen = (np.fromfile(kd / f"{n}.bin", np.float32).astype(float) for n in ("energies", "mu", "mu_en"))
    spec = np.zeros(14)
    for g_, (bins, shape) in enumerate(energies_per_group):
        sh = np.asarray(shape, float)
        c = (sh * E[bins] * mu[bins]).sum() / (sh * E[bins] * muen[bins]).sum()
        spec[bins] = w[g_] * c * sh
    spec = spec / spec.sum()
    model = {"spectrum": spec.tolist(), "group_weights": w.tolist(), "basis": basis, "beams": [float(pp["gantry"][b]) for b in bs],
             "weighted_sum_score": r}
    Path(out).write_text(json.dumps(model, indent=1))
    print("->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_51")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("runs", nargs="+")
    e.add_argument("--save", default=None)
    f = sub.add_parser("fit-spectrum")
    f.add_argument("--basis", nargs="+", required=True)
    f.add_argument("--groups", required=True, help="JSON: [[bins], [shape]] per basis run, as the basis runs used")
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "eval":
        res = cmd_eval(a.patient, a.runs)
        if a.save:
            Path(a.save).write_text(json.dumps(res, indent=1))
    else:
        cmd_fit(a.patient, a.basis, a.out, json.loads(Path(a.groups).read_text()))


if __name__ == "__main__":
    main()
