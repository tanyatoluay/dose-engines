"""Full patients: one workbook and figures over every patient, from each patient's
<P>/Dec15_<P>_all_engines_summary.json (engines_vs_portpy.py).

    python summary_all_patients.py --dir "update meeting/full patients"

PortPy (Eclipse AAA) is the reference; matRad (pyRadPlan), OpenTPS (CCC, tuned) and matRad MC (pyRadMC)
are compared on the same CT voxels, the same beamlets and the same plan, each with one global factor
from the same rule (least squares on the open fields above 20 % of PortPy's maximum, same support).
Research use only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENG = ["pb", "ot", "mc"]
ENG_LABEL = {"pb": "matRad (pyRadPlan)", "ot": "OpenTPS (CCC, tuned)", "mc": "matRad MC (pyRadMC)"}
SHORT = {"pb": "matRad", "ot": "OpenTPS", "mc": "matRad MC"}
COLOR = {"pb": "#e07b39", "ot": "#1baf7a", "mc": "#2a6fdb"}
ORGANS = ["PTV", "GTV", "CORD", "ESOPHAGUS", "HEART", "LUNG_L", "LUNG_R", "LUNGS_NOT_GTV"]
LABEL = {"PTV": "PTV", "GTV": "GTV", "CORD": "Spinal cord", "ESOPHAGUS": "Oesophagus", "HEART": "Heart",
         "LUNG_L": "Lung L", "LUNG_R": "Lung R", "LUNGS_NOT_GTV": "Lungs - GTV"}
TOL = 1.0


def load(d: Path):
    """One summary per patient: its full folder <P>/ if there is one, else <P>_preliminary.../ (an engine
    still being computed). Engines missing from a patient are filled with empty values and marked pending."""
    found = {}
    for f in d.glob("*/Dec15_*_all_engines_summary.json"):
        s = json.loads(f.read_text())
        full = f.parent.name == s["patient"]
        if s["patient"] not in found or full:
            found[s["patient"]] = s
    out = {}
    for p in sorted(found, key=lambda q: int(q.rsplit("_", 1)[1])):
        s = found[p]
        s["missing"] = [e for e in ENG if e not in s["plan_3d"]]
        for e in s["missing"]:
            s["plan_3d"][e] = {"g3": float("nan"), "g2": float("nan"), "ratio": {}}
            s["calibration"][e] = {"k": None, "open_relative_rms_above_20pct": None, "plan_dose_outside_portpy_support_pct": None}
            for org in [s["organs_all_slices"]] + [rr["organs"] for rr in s["repetitions"]]:
                for o in org.values():
                    o[f"{e}_diff_gy"], o[f"{e}_pass"] = None, None
        out[p] = s
    return out


def figures(S, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pats = list(S)
    short = [p.replace("Lung_Patient_", "P") for p in pats]
    w = 0.8 / len(ENG)
    offs = (np.arange(len(ENG)) - (len(ENG) - 1) / 2) * w
    fig, axes = plt.subplots(2, 1, figsize=(max(9, 0.9 * len(pats) + 3), 7.5), sharex=True)
    for ax, key, lab in ((axes[0], "g3", "3 % / 3 mm"), (axes[1], "g2", "2 % / 2 mm")):
        for off, e in zip(offs, ENG):
            ax.bar(np.arange(len(pats)) + off, [100 * S[p]["plan_3d"][e][key] for p in pats], w, color=COLOR[e],
                   label=ENG_LABEL[e])
        ax.set_ylabel(f"3D gamma {lab} (%)")
        ax.set_ylim(40, 102)
        ax.grid(axis="y", color="#eee")
    axes[0].legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    axes[1].set_xticks(range(len(pats)), short)
    axes[0].set_title("Whole plan, every engine vs PortPy (Eclipse AAA), same CT voxels, same calibration rule",
                      fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "gamma_by_patient.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axhspan(-TOL, TOL, color="#e6e6e6", zorder=0)
    ax.axhline(0, color="#999", lw=0.8)
    for off, e in zip(offs, ENG):
        for x, o in enumerate(ORGANS):
            v = [S[p]["organs_all_slices"][o][f"{e}_diff_gy"] for p in pats
                 if S[p]["organs_all_slices"].get(o, {}).get("voxels") and S[p]["organs_all_slices"][o].get(f"{e}_diff_gy") is not None]
            if not v:
                continue
            ax.scatter(np.full(len(v), x + off) + np.random.default_rng(x).uniform(-0.04, 0.04, len(v)), v, s=18,
                       color=COLOR[e], alpha=0.7, zorder=2, label=ENG_LABEL[e] if x == 0 else None)
            ax.plot([x + off - w / 2.5, x + off + w / 2.5], [np.median(v)] * 2, color=COLOR[e], lw=2.5, zorder=3)
    ax.set_xticks(range(len(ORGANS)), [LABEL[o] for o in ORGANS], fontsize=9)
    ax.set_ylabel("engine - PortPy, judged metric (Gy)")
    ax.set_title(f"Every patient (dots; bar = median): D95 for targets, Dmax for serial, mean for parallel organs; "
                 f"grey = +-{TOL:g} Gy", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "organ_differences_all_patients.png", dpi=120)
    plt.close(fig)
    return [fig_dir / "gamma_by_patient.png", fig_dir / "organ_differences_all_patients.png"]


def write(S, out_xlsx, pngs):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter as L
    F, FB, FT = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True), Font(name="Arial", size=12, bold=True)
    HEAD = PatternFill("solid", start_color="DCE6F2")
    PASS, FAIL = PatternFill("solid", start_color="E2EFDA"), PatternFill("solid", start_color="FCE4D6")
    pats = list(S)

    def c(ws, r, col, v, font=F, fill=None, fmt=None):
        if isinstance(v, float) and not np.isfinite(v):
            v = None
        x = ws.cell(row=r, column=col, value=v)
        x.font = font
        if fill:
            x.fill = fill
        if fmt:
            x.number_format = fmt
        return x

    def hdr(ws, r, labels):
        for j, h in enumerate(labels, 1):
            x = c(ws, r, j, h, FB, HEAD)
            x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[r].height = 34

    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    lines = [("Full patients: every engine against PortPy (Eclipse AAA), the main aim", FT),
             ("Research use only. Not for clinical use.", F), ("", F),
             (f"Patients ({len(pats)}): " + ", ".join(pats), F),
             *[(f"{p}: {', '.join(ENG_LABEL[e] for e in S[p]['missing'])} still being computed; shown as 'pending' / empty.", FB)
               for p in pats if S[p]["missing"]],
             ("Engines: matRad (pyRadPlan, SVD pencil beam), OpenTPS (collapsed cone, beam model tuned on Lung_Patient_51's open "
              "fields, Dec 8, the same model for every patient), matRad MC (pyRadMC Monte Carlo).", F),
             ("Same for every patient and engine: Dec 8's plan workflow (default protocol weights), PortPy's own beamlets with the "
              "same weights, the DICOM CT voxels inside PortPy's box (PortPy upsampled trilinearly by physical position, the "
              "others computed directly on the CT voxels), and one calibration rule: one global factor per engine and patient, "
              "least squares on the open fields above 20 % of PortPy's maximum, engine dose kept only where PortPy's beam has "
              "dose (same support), applied the same way to the plan.", F),
             ("Organs judged as on Dec 1 / Dec 8: +-1 Gy, targets D95, serial organs Dmax, parallel organs mean. Each patient's "
              "own folder has the full workbook (10 repetitions x 10 random CT slices, dose matrices, fluence maps).", F),
             ("matRad MC has statistical noise (~2 % per voxel), which raises Dmax and lowers D95 slightly by itself.", F),
             ("", F), ("Sheets: Overview (per patient), Organs (judged differences, every patient), Calibration (factors and "
                       "checks), Pass rates (per engine and organ, over patients).", F)]
    for i, (t, f) in enumerate(lines, 1):
        c(ws, i, 1, t, f)
    ws.column_dimensions["A"].width = 170

    ws = wb.create_sheet("Overview")
    lab = ["Patient", "CT voxels compared", "Prescription (Gy)"]
    for e in ENG:
        lab += [f"{SHORT[e]}: gamma 3%/3mm", f"{SHORT[e]}: gamma 2%/2mm", f"{SHORT[e]}: organs passed"]
    hdr(ws, 1, lab)
    for i, p in enumerate(pats, 2):
        s = S[p]
        org = s["organs_all_slices"]
        c(ws, i, 1, p, FB)
        c(ws, i, 2, s.get("n_voxels"), F, fmt="#,##0")
        c(ws, i, 3, s.get("rx"), F, fmt="0")
        for j, e in enumerate(ENG):
            col = 4 + 3 * j
            c(ws, i, col, s["plan_3d"][e]["g3"], F, fmt="0.0%")
            c(ws, i, col + 1, s["plan_3d"][e]["g2"], F, fmt="0.0%")
            ok = sum(bool(org[o].get(f"{e}_pass")) for o in org if org[o]["voxels"])
            n = sum(1 for o in org if org[o]["voxels"])
            c(ws, i, col + 2, "pending" if e in s["missing"] else f"{ok} / {n}", F)
    r = len(pats) + 2
    c(ws, r, 1, "Mean", FB, HEAD)
    for j in range(len(ENG)):
        for k in (0, 1):
            col = 4 + 3 * j + k
            c(ws, r, col, f"=AVERAGE({L(col)}2:{L(col)}{r - 1})", FB, HEAD, "0.0%")
    ws.column_dimensions["A"].width = 18
    for j in range(2, 4 + 3 * len(ENG)):
        ws.column_dimensions[L(j)].width = 14
    ws.freeze_panes = "B2"
    ws.add_image(XLImage(str(pngs[0])), f"A{r + 3}")

    ws = wb.create_sheet("Organs")
    lab = ["Patient", "Organ", "Judged", "PortPy (Gy)"] + [f"{SHORT[e]} - PortPy (Gy)" for e in ENG] \
        + [f"{SHORT[e]}: passed repetitions" for e in ENG]
    hdr(ws, 1, lab)
    r = 2
    for p in pats:
        s = S[p]
        for o in ORGANS:
            x = s["organs_all_slices"].get(o)
            if not x or not x["voxels"]:
                continue
            c(ws, r, 1, p, FB)
            c(ws, r, 2, LABEL[o])
            c(ws, r, 3, x["judged"])
            c(ws, r, 4, x["ecl"][x["judged"]], F, fmt="0.00")
            for j, e in enumerate(ENG):
                c(ws, r, 5 + j, x[f"{e}_diff_gy"], FB, (None if x[f"{e}_pass"] is None else PASS if x[f"{e}_pass"] else FAIL), "+0.00;-0.00;0.00")
                reps = [rr["organs"][o] for rr in s["repetitions"] if rr["organs"][o]["voxels"]]
                c(ws, r, 5 + len(ENG) + j, "pending" if e in s["missing"] else f"{sum(bool(q[f'{e}_pass']) for q in reps)} / {len(reps)}")
            r += 1
    ws.column_dimensions["A"].width = 18
    for j in range(2, 12):
        ws.column_dimensions[L(j)].width = 15
    ws.freeze_panes = "C2"
    ws.add_image(XLImage(str(pngs[1])), "M2")

    ws = wb.create_sheet("Pass rates")
    hdr(ws, 1, ["Organ (judged)"] + [f"{SHORT[e]}: patients passed" for e in ENG]
        + [f"{SHORT[e]}: median diff (Gy)" for e in ENG])
    for i, o in enumerate(ORGANS, 2):
        c(ws, i, 1, LABEL[o], FB)
        for j, e in enumerate(ENG):
            xs = [S[p]["organs_all_slices"][o] for p in pats if S[p]["organs_all_slices"].get(o, {}).get("voxels")
                  and e not in S[p]["missing"]]
            c(ws, i, 2 + j, f"{sum(bool(x[f'{e}_pass']) for x in xs)} / {len(xs)}")
            v = [x[f"{e}_diff_gy"] for x in xs if x.get(f"{e}_diff_gy") is not None]
            c(ws, i, 2 + len(ENG) + j, float(np.median(v)) if v else None, F, fmt="+0.00;-0.00;0.00")
    ws.column_dimensions["A"].width = 20
    for j in range(2, 8):
        ws.column_dimensions[L(j)].width = 18

    ws = wb.create_sheet("Calibration")
    lab = ["Patient", "Same CT voxels in all files", "DICOM grid = plan grid"]
    for e in ENG:
        lab += [f"{SHORT[e]}: k", f"{SHORT[e]}: open-field RMS (> 20 %)", f"{SHORT[e]}: plan dose outside PortPy support (%)"]
    hdr(ws, 1, lab)
    for i, p in enumerate(pats, 2):
        s = S[p]
        c(ws, i, 1, p, FB)
        for col, key in ((2, "voxels_same_in_all_files"), (3, "grid_matches_plan_files")):
            v = s["checks"][key]
            c(ws, i, col, "yes" if v else "NO", F, PASS if v else FAIL)
        for j, e in enumerate(ENG):
            cal = s["calibration"][e]
            col = 4 + 3 * j
            c(ws, i, col, cal["k"], F, fmt="0.0000E+00")
            c(ws, i, col + 1, cal["open_relative_rms_above_20pct"], F, fmt="0.0%")
            c(ws, i, col + 2, cal["plan_dose_outside_portpy_support_pct"], F, fmt="0.00")
    ws.column_dimensions["A"].width = 18
    for j in range(2, 4 + 3 * len(ENG)):
        ws.column_dimensions[L(j)].width = 15
    wb.save(out_xlsx)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()
    d = Path(a.dir)
    S = load(d)
    if not S:
        raise SystemExit("no patient summaries found")
    fig_dir = d / "figures"
    fig_dir.mkdir(exist_ok=True)
    pngs = figures(S, fig_dir)
    out = d / "Full_patients_PortPy_vs_all_engines.xlsx"
    write(S, out, pngs)
    print("patients:", ", ".join(S), "->", out)


if __name__ == "__main__":
    main()
