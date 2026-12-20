"""Before / after: pyRadPlan on its own 5 mm beamlet grid vs on PortPy's beamlet lattice.

    .venv/bin/python scripts/lattice_vs_grid_summary.py --patient Lung_Patient_51

Reads results/ct_grid/<patient>/{open_fields, plan} (pyRadPlan's own grid, fluence regridded) and
{open_fields_lattice, plan_lattice} (scripts/compare_dose_matrices.py --portpy-lattice, then
scripts/ct_grid_plan.py --portpy-lattice). Organ metrics are those of the Dec 1 meeting
(update meeting/Dec 1/random_slices.py: parallel = mean, serial = Dmax, targets = D95, +-1 Gy),
over all comparison voxels and over the same 10 x 10 random slices. Writes
results/ct_grid/<patient>/lattice_vs_5mm.{json,md}. Research use only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("random_slices", ROOT / "update meeting" / "Dec 1" / "random_slices.py")
RS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RS)

VARIANTS = {"5mm": ("plan", "open_fields", "pyRadPlan 5 mm grid, fluence regridded"),
            "lattice": ("plan_lattice", "open_fields_lattice", "pyRadPlan on PortPy's beamlet lattice")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_51")
    a = ap.parse_args()
    P = a.patient
    res = {}
    for key, (plan_dir, open_dir, label) in VARIANTS.items():
        d = RS.load(P, plan_dir, open_dir)
        _, _, rep_res, whole = RS.run(d)
        o, p = d["open"], d["plan"]
        res[key] = {
            "label": label,
            "open_fields": {"k": o["global_scale_portpy_per_pyradplan"], "flip": o["flip_xy"], **o["total"],
                            "per_beam": [{kk: b[kk] for kk in ("gantry", "scale_rel_to_global", "gamma_3pct_3mm",
                                                               "common_over_portpy_footprint")} for b in o["per_beam"]]},
            "plan_gamma": {c: p["gamma_plan"][c]["pass"] for c in p["gamma_plan"]},
            "plan_gamma_per_organ_3pct_3mm": {k: v["pass"] for k, v in p["gamma_plan"]["3pct_3mm"]["per_organ"].items()},
            "organs": {org: {"judged": w["judged"], "portpy": w["portpy"][w["judged"]],
                             "pyradplan": w["pyradplan"][w["judged"]], "diff_gy": w["diff_gy"],
                             "random_reps_mean": float(np.nanmean([r["organs"][org]["diff_gy"] for r in rep_res])),
                             "random_reps_sd": float(np.nanstd([r["organs"][org]["diff_gy"] for r in rep_res])),
                             "passed": int(sum(bool(r["organs"][org]["pass"]) for r in rep_res)),
                             "reps_with_organ": int(sum(r["organs"][org]["pass"] is not None for r in rep_res))}
                       for org, w in whole.items() if w["voxels"]},
        }
    out = ROOT / "results" / "ct_grid" / P
    (out / "lattice_vs_5mm.json").write_text(json.dumps({"patient": P, **res}, indent=1, default=float))

    A, B = res["5mm"], res["lattice"]
    L = [f"# {P}: pyRadPlan beamlets on its own 5 mm grid vs on PortPy's lattice", "",
         "Same plan fluence; PortPy = Eclipse inf_matrix_full. Differences are pyRadPlan - PortPy.", "",
         "## Open fields (every beamlet at weight 1)", "",
         "| | 5 mm grid (common footprint) | PortPy lattice |", "|---|---|---|",
         f"| k (PortPy / pyRadPlan) | {A['open_fields']['k']:.4f} | {B['open_fields']['k']:.4f} |",
         f"| relative RMS (>20 %) | {A['open_fields']['relative_rms_above_20pct']:.4f} | {B['open_fields']['relative_rms_above_20pct']:.4f} |",
         f"| gamma 3%/3mm | {A['open_fields']['gamma_3pct_3mm']:.4f} | {B['open_fields']['gamma_3pct_3mm']:.4f} |",
         f"| gamma 2%/2mm | {A['open_fields']['gamma_2pct_2mm']:.4f} | {B['open_fields']['gamma_2pct_2mm']:.4f} |"]
    for t in ("lung", "soft_tissue", "bone"):
        L.append(f"| ratio in {t} (>50 %) | {A['open_fields']['ratio_pyradplan_over_portpy_by_tissue_above_50pct'][t]} | "
                 f"{B['open_fields']['ratio_pyradplan_over_portpy_by_tissue_above_50pct'][t]} |")
    L += ["", "| beam | gamma 3%/3mm 5 mm | gamma 3%/3mm lattice | scale/global 5 mm | scale/global lattice |",
          "|---|---|---|---|---|"]
    for x, y in zip(A["open_fields"]["per_beam"], B["open_fields"]["per_beam"]):
        L.append(f"| G{x['gantry']:.0f} | {x['gamma_3pct_3mm']:.4f} | {y['gamma_3pct_3mm']:.4f} | "
                 f"{x['scale_rel_to_global']:.4f} | {y['scale_rel_to_global']:.4f} |")
    L += ["", "## Plan", "", "| | 5 mm grid | PortPy lattice |", "|---|---|---|",
          f"| gamma 3%/3mm | {A['plan_gamma']['3pct_3mm']:.4f} | {B['plan_gamma']['3pct_3mm']:.4f} |",
          f"| gamma 2%/2mm | {A['plan_gamma']['2pct_2mm']:.4f} | {B['plan_gamma']['2pct_2mm']:.4f} |", "",
          "| Organ | Metric | all slices, 5 mm | all slices, lattice | random reps, 5 mm | random reps, lattice |",
          "|---|---|---|---|---|---|"]
    for org in A["organs"]:
        x, y = A["organs"][org], B["organs"].get(org)
        if y is None:
            continue
        L.append(f"| {RS.LABEL.get(org, org)} | {x['judged']} | {x['diff_gy']:+.2f} | {y['diff_gy']:+.2f} | "
                 f"{x['random_reps_mean']:+.2f} ({x['passed']}/{x['reps_with_organ']}) | "
                 f"{y['random_reps_mean']:+.2f} ({y['passed']}/{y['reps_with_organ']}) |")
    (out / "lattice_vs_5mm.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
