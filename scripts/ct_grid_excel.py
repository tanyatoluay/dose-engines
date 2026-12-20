"""Organ x beam dose matrices for the plan comparison, both engines, as Excel + heatmaps.

    .venv/bin/python scripts/ct_grid_excel.py --patient Lung_Patient_101

Input: results/ct_grid/<patient>/plan/per_beam.npz (ct_grid_plan.py): the dose each beam gives
every CT voxel inside PortPy's calculation box, for one plan, computed with pyRadPlan (on the CT
grid itself) and with PortPy (full and sparse matrix; each CT voxel takes the dose of the PortPy
dose voxel it belongs to, i.e. PortPy upsampled 3 x 3 x 1), all in Gy over the whole treatment.
Organs: PortPy's own masks, the same voxels for both engines.

Clinical_metrics (comparison workbook): each organ judged by its clinical metric, ±1 Gy:
parallel organs (lungs, heart) by the mean dose, serial organs (cord, oesophagus) by the
maximum, targets (PTV, GTV) by D95.

Outputs in results/ct_grid/<patient>/: excel/organ_beam_dose_{PortPy,pyRadPlan,comparison}.xlsx,
excel/organ_beam_voxels.xlsx (every organ voxel, streamed), figures/, plan/organ_beam.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
PATIENT, RX, NFX = "", 60.0, 30   # set in main from plan.json
XL = FIG = CMPD = None
TOL_GY = 1.0
# organ -> (type, metric it is judged by)
CLINICAL = {"PTV": ("target", "D95"), "GTV": ("target", "D95"), "CORD": ("serial", "max"),
            "ESOPHAGUS": ("serial", "max"), "HEART": ("parallel", "mean"), "LUNG_L": ("parallel", "mean"),
            "LUNG_R": ("parallel", "mean"), "LUNGS_NOT_GTV": ("parallel", "mean")}
CORR = []               # README lines on the corrections used (from plan.json)
ORGANS = ["PTV", "GTV", "CORD", "ESOPHAGUS", "HEART", "LUNG_L", "LUNG_R", "LUNGS_NOT_GTV"]
LABEL = {"PTV": "PTV", "GTV": "GTV", "CORD": "Cord", "ESOPHAGUS": "Oesophagus", "HEART": "Heart",
         "LUNG_L": "Lung L", "LUNG_R": "Lung R", "LUNGS_NOT_GTV": "Lungs - GTV"}
METRICS = ["mean", "max", "D2", "D50", "D95", "D98", "V5", "V10", "V20", "V30"]

F = Font(name="Arial", size=10)
FB = Font(name="Arial", size=10, bold=True)
FT = Font(name="Arial", size=12, bold=True)
HEAD = PatternFill("solid", start_color="DCE6F2")


def load():
    d = np.load(CMPD / "per_beam.npz")
    gantry = [float(g) for g in d["gantry"]]
    vin = {o: d[f"vox_{o}"] if f"vox_{o}" in d else np.array([], np.int64) for o in ORGANS}  # positions into the CT voxels
    return d, gantry, vin


def per_beam(D, idx):
    """rows = beams: mean and max over the organ voxels idx; NaN when idx is empty."""
    if len(idx) == 0:
        return np.full(D.shape[1], np.nan), np.full(D.shape[1], np.nan)
    sub = D[idx]
    return sub.mean(0), sub.max(0)


def metrics(dose, idx):
    if len(idx) == 0:
        return {m: np.nan for m in METRICS}
    v = np.sort(dose[idx])[::-1]
    q = lambda p: float(v[min(len(v) - 1, int(np.ceil(p / 100 * len(v))) - 1)])  # dose to the hottest p %
    return {"mean": float(v.mean()), "max": float(v[0]), "D2": q(2), "D50": q(50), "D95": q(95), "D98": q(98),
            **{f"V{t}": float((v >= t).mean() * 100) for t in (5, 10, 20, 30)}}


# ------------------------------------------------------------------ Excel helpers
def style_header(ws, row, ncol):
    for c in range(1, ncol + 1):
        cell = ws.cell(row=row, column=c)
        cell.font, cell.fill = FB, HEAD
        cell.alignment = Alignment(horizontal="center", wrap_text=True)


def write_matrix(ws, top, title, gantry, cols, values, fmt="0.00", total="sum", note=None):
    """values: beams x organs. Writes title, header, one row per beam and a total row.
    total='sum' -> SUM formula down each column; 'max' -> MAX formula; None -> no total row."""
    ws.cell(row=top, column=1, value=title).font = FT
    if note:
        ws.cell(row=top + 1, column=1, value=note).font = Font(name="Arial", size=9, italic=True)
    h = top + 2
    ws.cell(row=h, column=1, value="Beam (gantry)")
    for j, o in enumerate(cols):
        ws.cell(row=h, column=2 + j, value=LABEL.get(o, o))
    style_header(ws, h, 1 + len(cols))
    for i, g in enumerate(gantry):
        r = h + 1 + i
        ws.cell(row=r, column=1, value=f"{g:.0f}°").font = F
        for j in range(len(cols)):
            v = values[i, j]
            c = ws.cell(row=r, column=2 + j, value=None if np.isnan(v) else round(float(v), 4))
            c.font, c.number_format = F, fmt
            if np.isnan(v):
                c.value = "no data"
    if total:
        r = h + 1 + len(gantry)
        ws.cell(row=r, column=1, value="All beams" if total == "sum" else "Highest single beam").font = FB
        for j in range(len(cols)):
            L = get_column_letter(2 + j)
            rng = f"{L}{h + 1}:{L}{h + len(gantry)}"
            c = ws.cell(row=r, column=2 + j,
                        value=f'=IF(COUNT({rng})=0,"no data",{"SUM" if total == "sum" else "MAX"}({rng}))')
            c.font, c.number_format = FB, fmt
    return h  # header row


def widths(ws, first=22, rest=13, n=12):
    ws.column_dimensions["A"].width = first
    for c in range(2, n + 2):
        ws.column_dimensions[get_column_letter(c)].width = rest


def readme(wb, lines):
    ws = wb.active
    ws.title = "README"
    for i, line in enumerate(lines, 1):
        ws.cell(row=i, column=1, value=line).font = FT if i == 1 else F
    ws.column_dimensions["A"].width = 120


def engine_workbook(name, D, gantry, vin, dose_total):
    wb = Workbook()
    readme(wb, [
        f"Organ x beam dose, {name}, {PATIENT}, one plan (default weights, optimised on the 5 mm pyRadPlan matrix)",
        f"Units: Gy, total over {NFX} fractions. Rows = the beams (gantry angle). Columns = organs.",
        ("Organ voxels = the organ's CT voxels (0.98 x 0.98 x 3 mm) inside PortPy's calculation box, PortPy's own masks, "
         "the same voxels for both engines. PortPy: each CT voxel has the dose of the PortPy dose voxel (2.93 x 2.93 x 3 mm) "
         "it belongs to (upsampled, no interpolation). pyRadPlan: dose computed on the CT grid itself, no resampling."),
        "Heart: lies entirely outside PortPy's calculation box, so there is no PortPy dose for it ('no data').",
        "Mean_per_beam: mean dose the organ gets from each beam. The beams add up, so 'All beams' = the organ's mean dose.",
        "Max_per_beam: the highest dose any organ voxel gets from that beam. Maxima do not add up.",
        "Share_per_beam: each beam's share of the organ's mean dose (formulas on Mean_per_beam).",
        "Organ_metrics: dose-volume metrics of the total dose. Dx = dose to the hottest x %, Vx = % of the organ at x Gy or more.",
        ("Per voxel: ~750,000 organ voxels, see organ_beam_voxels.xlsx and "
         f"{CMPD.relative_to(ROOT)}/per_beam.npz (dose from each beam for every CT voxel)."),
        f"Values were computed by scripts/ct_grid_excel.py from {CMPD.relative_to(ROOT)}/per_beam.npz.",
        f"PortPy doses are divided by k = {K:.4g} (PortPy units per pyRadPlan unit, fitted on open fields on the CT grid).",
        *CORR,
    ])
    mean = np.column_stack([per_beam(D, vin[o])[0] for o in ORGANS])
    mx = np.column_stack([per_beam(D, vin[o])[1] for o in ORGANS])
    ws = wb.create_sheet("Mean_per_beam")
    write_matrix(ws, 1, f"Mean organ dose from each beam, {name} (Gy)", gantry, ORGANS, mean)
    widths(ws)
    ws.freeze_panes = "B4"
    ws = wb.create_sheet("Max_per_beam")
    write_matrix(ws, 1, f"Highest organ dose from each beam, {name} (Gy)", gantry, ORGANS, mx, total="max",
                 note="Bottom row = the largest single-beam maximum; the organ's total maximum is on Organ_metrics.")
    widths(ws)
    ws = wb.create_sheet("Share_per_beam")
    ws.cell(row=1, column=1, value=f"Share of the organ's mean dose from each beam, {name}").font = FT
    ws.cell(row=3, column=1, value="Beam (gantry)")
    for j, o in enumerate(ORGANS):
        ws.cell(row=3, column=2 + j, value=LABEL[o])
    style_header(ws, 3, 1 + len(ORGANS))
    for i, g in enumerate(gantry):
        ws.cell(row=4 + i, column=1, value=f"{g:.0f}°").font = F
        for j in range(len(ORGANS)):
            L = get_column_letter(2 + j)
            c = ws.cell(row=4 + i, column=2 + j,
                        value=f'=IFERROR(Mean_per_beam!{L}{4 + i}/Mean_per_beam!{L}{4 + len(gantry)},"no data")')
            c.font, c.number_format = F, "0.0%"
    widths(ws)
    # metrics
    ws = wb.create_sheet("Organ_metrics")
    ws.cell(row=1, column=1, value=f"Dose-volume metrics of the total dose, {name} (organ part inside PortPy's box)").font = FT
    ws.cell(row=3, column=1, value="Metric")
    for j, o in enumerate(ORGANS):
        ws.cell(row=3, column=2 + j, value=LABEL[o])
    style_header(ws, 3, 1 + len(ORGANS))
    mets = {o: metrics(dose_total, vin[o]) for o in ORGANS}
    for i, m in enumerate(METRICS):
        unit = "%" if m.startswith("V") else "Gy"
        ws.cell(row=4 + i, column=1, value=f"{m} ({unit})").font = F
        for j, o in enumerate(ORGANS):
            v = mets[o][m]
            c = ws.cell(row=4 + i, column=2 + j, value="no data" if np.isnan(v) else round(v, 3))
            c.font, c.number_format = F, "0.00"
    widths(ws)
    return wb, mean, mx, mets


def clinical_sheet(wb, mets_pp, mets_rp):
    """Each organ by its clinical metric: parallel -> mean, serial -> max, target -> D95."""
    ws = wb.create_sheet("Clinical_metrics", 1)          # right after README
    ws.cell(row=1, column=1, value=f"Organs judged by their clinical metric, PortPy - pyRadPlan, tolerance ±{TOL_GY:g} Gy").font = FT
    ws.cell(row=2, column=1, value="Parallel organs: mean dose. Serial organs: maximum dose. Targets: D95 (dose to 95 % "
            "of the volume). Organ part inside PortPy's calculation box.").font = Font(name="Arial", size=9, italic=True)
    hdr = ["Organ", "Type", "Metric", "PortPy (Gy)", "pyRadPlan (Gy)", "PortPy - pyRadPlan (Gy)", f"Within ±{TOL_GY:g} Gy"]
    for j, h in enumerate(hdr, 1):
        ws.cell(row=4, column=j, value=h)
    style_header(ws, 4, len(hdr))
    for i, o in enumerate(o_ for o_ in ORGANS if o_ in CLINICAL):
        r = 5 + i
        kind, m = CLINICAL[o]
        vp, vr = mets_pp[o][m], mets_rp[o][m]
        vals = [LABEL[o], kind, m]
        if np.isnan(vp) or np.isnan(vr):
            vals += ["no data"] * 4
        else:
            vals += [round(vp, 2), round(vr, 2), round(vp - vr, 2), "yes" if abs(vp - vr) <= TOL_GY else "no"]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=r, column=j, value=v)
            c.font = F
            if j in (4, 5):
                c.number_format = "0.00"
            if j == 6 and isinstance(v, float):
                c.number_format = "+0.00;-0.00;0.00"
    ws.column_dimensions["A"].width = 16
    for L in "BCDEFG":
        ws.column_dimensions[L].width = 18


def comparison_workbook(gantry, mean_pp, mean_rp, mets_pp, mets_rp, mean_sp, vox_data=None):
    wb = Workbook()
    readme(wb, [
        f"PortPy vs pyRadPlan, organ x beam, {PATIENT}, same plan, same organ voxels (inside PortPy's box)",
        f"Clinical_metrics: each organ judged by its clinical metric (parallel organs: mean, serial organs: max, targets: D95), "
        f"PortPy - pyRadPlan, within ±{TOL_GY:g} Gy or not.",
        f"PortPy_mean and pyRadPlan_mean: mean organ dose from each beam (Gy, {NFX} fractions), copied from the two engine workbooks.",
        "Diff_Gy = PortPy - pyRadPlan (formulas). Positive = PortPy gives more dose.",
        "Diff_pct = (PortPy - pyRadPlan) / pyRadPlan (formulas). Shows '< threshold' where pyRadPlan gives less than the threshold in cell B2 (0.5 Gy), 'n/a' where there is no data.",
        "Organ_voxel_summary: per organ, the voxel-by-voxel differences summarised: mean, SD, 5th/95th percentile, largest |difference|, share of voxels within the 1 Gy tolerance.",
        "Gamma: 3D gamma pass rates with both doses on the CT voxels, open fields per beam and the plan per organ.",
        "Voxels: the CT voxels (0.98 x 0.98 x 3 mm) inside PortPy's box, PortPy's own organ masks, 1-1 for both engines. "
        "Voxel_comparison is in organ_beam_voxels.xlsx (too many rows to recompute here with formulas); "
        "Organ_voxel_summary values are computed in Python from the same numbers.",
        "Metrics: dose-volume metrics of the total dose for both engines and their difference (formulas).",
        "PortPy_sparse_mean: the same with PortPy's sparse matrix, to show the truncation effect.",
        "Heart: no PortPy data (outside its calculation box).",
        *CORR,
    ])
    for name, M in (("PortPy_mean", mean_pp), ("pyRadPlan_mean", mean_rp), ("PortPy_sparse_mean", mean_sp)):
        ws = wb.create_sheet(name)
        write_matrix(ws, 1, f"Mean organ dose from each beam, {name.replace('_mean', '').replace('_', ' ')} (Gy)",
                     gantry, ORGANS, M)
        widths(ws)
    nrow = len(gantry) + 1   # beams + total
    for name, kind in (("Diff_Gy", "gy"), ("Diff_pct", "pct")):
        ws = wb.create_sheet(name)
        ws.cell(row=1, column=1, value="PortPy minus pyRadPlan, mean organ dose from each beam " +
                ("(Gy)" if kind == "gy" else "(relative to pyRadPlan)")).font = FT
        if kind == "pct":
            ws.cell(row=2, column=1, value="Threshold (Gy):").font = FB
            c = ws.cell(row=2, column=2, value=0.5)
            c.font, c.number_format = Font(name="Arial", size=10, color="0000FF"), "0.0"
            c.comment = Comment("Input. Cells where pyRadPlan's dose is below this show '< threshold': a percentage "
                                "of a near-zero dose is not meaningful. Same rule as the heatmap in the deck.", "organ_beam.py")
        ws.cell(row=3, column=1, value="Beam (gantry)")
        for j, o in enumerate(ORGANS):
            ws.cell(row=3, column=2 + j, value=LABEL[o])
        style_header(ws, 3, 1 + len(ORGANS))
        for i in range(nrow):
            r = 4 + i
            ws.cell(row=r, column=1, value=(f"{gantry[i]:.0f}°" if i < len(gantry) else "All beams")).font = FB if i == len(gantry) else F
            for j in range(len(ORGANS)):
                L = get_column_letter(2 + j)
                a, b = f"PortPy_mean!{L}{r}", f"pyRadPlan_mean!{L}{r}"
                f = (f'=IF(OR(ISTEXT({a}),ISTEXT({b})),"n/a",{a}-{b})' if kind == "gy"
                     else f'=IF(OR(ISTEXT({a}),ISTEXT({b})),"n/a",IF({b}<$B$2,"< threshold",({a}-{b})/{b}))')
                c = ws.cell(row=r, column=2 + j, value=f)
                c.font, c.number_format = F, ("+0.00;-0.00;0.00" if kind == "gy" else "+0.0%;-0.0%;0.0%")
        widths(ws)
    clinical_sheet(wb, mets_pp, mets_rp)
    ws = wb.create_sheet("Metrics")
    ws.cell(row=1, column=1, value="Dose-volume metrics of the total dose (organ part inside PortPy's box)").font = FT
    hdr = ["Organ", "Metric", "pyRadPlan", "PortPy full", "PortPy - pyRadPlan"]
    for j, h in enumerate(hdr, 1):
        ws.cell(row=3, column=j, value=h)
    style_header(ws, 3, len(hdr))
    r = 4
    for o in ORGANS:
        for m in METRICS:
            unit = "%" if m.startswith("V") else "Gy"
            vr, vp = mets_rp[o][m], mets_pp[o][m]
            ws.cell(row=r, column=1, value=LABEL[o]).font = F
            ws.cell(row=r, column=2, value=f"{m} ({unit})").font = F
            for col, v in ((3, vr), (4, vp)):
                c = ws.cell(row=r, column=col, value="no data" if np.isnan(v) else round(v, 3))
                c.font, c.number_format = F, "0.00"
            c = ws.cell(row=r, column=5, value=f'=IF(OR(ISTEXT(C{r}),ISTEXT(D{r})),"n/a",D{r}-C{r})')
            c.font, c.number_format = F, "+0.00;-0.00;0.00"
            r += 1
    ws.column_dimensions["A"].width = 16
    for L in "BCDE":
        ws.column_dimensions[L].width = 18
    ws.freeze_panes = "C4"
    if vox_data is not None:
        voxel_sheets_ct(wb, *vox_data)
    gamma_sheet_ct(wb)
    return wb


def voxel_sheets_ct(wb, allv, xyz, member, tot_rp, tot_pp, prescription=None, tol=None):
    """CT grid: per-organ voxel summary as values (Python) + the voxel table as its own
    streamed workbook (organ_beam_voxels.xlsx), since ~750k rows of formulas are too heavy."""
    from openpyxl import Workbook as WB
    prescription = RX if prescription is None else prescription
    tol = TOL_GY / prescription if tol is None else tol
    sm = wb.create_sheet("Organ_voxel_summary")
    sm.cell(row=1, column=1, value="Voxel-by-voxel differences of the total plan dose, per organ (PortPy - pyRadPlan), CT voxels").font = FT
    for r, (lab, v, fmt) in enumerate([("Prescription (Gy)", prescription, "0.0"),
                                       ("Tolerance (fraction of prescription)", tol, "0.0%"),
                                       ("Tolerance (Gy)", prescription * tol, "0.00")], 3):
        sm.cell(row=r, column=1, value=lab).font = FB
        c = sm.cell(row=r, column=2, value=v)
        c.font, c.number_format = F, fmt
    sh = ["Organ", "Voxels", "Mean pyRadPlan (Gy)", "Mean PortPy (Gy)", "Mean difference (Gy)", "SD of difference (Gy)",
          "5th percentile (Gy)", "95th percentile (Gy)", "Largest |difference| (Gy)", "Within tolerance (%)",
          "Mean difference within tolerance"]
    for j, h in enumerate(sh, 1):
        sm.cell(row=7, column=j, value=h)
    style_header(sm, 7, len(sh))
    for i, o in enumerate(ORGANS):
        r = 8 + i
        v = np.asarray(sorted(member[o]), dtype=np.int64)
        sm.cell(row=r, column=1, value=LABEL[o]).font = F
        sm.cell(row=r, column=2, value=int(len(v))).font = F
        if len(v) == 0:
            for j in range(3, 12):
                sm.cell(row=r, column=j, value="no data").font = F
            continue
        d = tot_pp[v] - tot_rp[v]
        vals = [tot_rp[v].mean(), tot_pp[v].mean(), d.mean(), d.std(ddof=1) if len(d) > 1 else np.nan,
                np.percentile(d, 5), np.percentile(d, 95), np.abs(d).max(), (np.abs(d) <= prescription * tol).mean()]
        for j, x in enumerate(vals):
            c = sm.cell(row=r, column=3 + j, value=round(float(x), 4))
            c.font, c.number_format = F, ("0.0%" if j == 7 else "+0.00;-0.00;0.00" if j in (2, 4, 5) else "0.00")
        sm.cell(row=r, column=11, value="yes" if abs(d.mean()) <= prescription * tol else "no").font = F
    sm.cell(row=9 + len(ORGANS), column=1,
            value="Computed in Python (organ_beam.py) from the voxel values in organ_beam_voxels.xlsx. "
                  "Heart: no voxels inside PortPy's box.").font = Font(name="Arial", size=9, italic=True)
    sm.column_dimensions["A"].width = 34
    for j in range(2, len(sh) + 1):
        sm.column_dimensions[get_column_letter(j)].width = 16
    # streamed voxel table
    vb = WB(write_only=True)
    ws = vb.create_sheet("Voxel_comparison")
    ws.append(["CT voxel (flat index)", "x (mm)", "y (mm)", "z (mm)", "Organs", "pyRadPlan total (Gy)",
               "PortPy total (Gy)", "PortPy - pyRadPlan (Gy)"])
    lab = {n: ", ".join(LABEL[o] for o in ORGANS if n in member[o]) for n in allv}
    for i, n in enumerate(allv):
        p = xyz(n)
        ws.append([int(CTIDX[n]), round(p[0], 2), round(p[1], 2), round(p[2], 1), lab[n],
                   round(float(tot_rp[n]), 4), round(float(tot_pp[n]), 4), f"=G{i + 2}-F{i + 2}"])
    vb.save(XL / "organ_beam_voxels.xlsx")


def gamma_sheet_ct(wb):
    cc = json.loads((CMPD / "plan.json").read_text())
    ws = wb.create_sheet("Gamma")
    ws.cell(row=1, column=1, value="3D global gamma pass rates, both doses on the CT voxels (0.98 x 0.98 x 3 mm)").font = FT
    ws.cell(row=2, column=1, value="Reference = PortPy (full matrix), evaluated = pyRadPlan x k; points below 10 % of the "
            "PortPy maximum excluded; search on 1 mm steps inside the DTA sphere.").font = Font(name="Arial", size=9, italic=True)
    hdr = ["Test field", "3%/3mm", "2%/2mm", "Points", "Scale / global k"]
    for j, h in enumerate(hdr, 1):
        ws.cell(row=4, column=j, value=h)
    style_header(ws, 4, len(hdr))
    of = cc["open_fields"]
    rows = [[f"Open fields, {len(of['per_beam'])} beams", of["total"]["gamma_3pct_3mm"], of["total"]["gamma_2pct_2mm"], of["total"]["gamma_points"], 1.0]]
    rows += [[f"Open field, beam {b['gantry']:.0f}°", b["gamma_3pct_3mm"], "not computed", "", b["scale_rel_to_global"]]
             for b in of["per_beam"]]
    gp = cc["gamma_plan"]
    rows.append(["Cross-check plan", gp["3pct_3mm"]["pass"], gp["2pct_2mm"]["pass"], gp["3pct_3mm"]["points"], ""])
    for r, vals in enumerate(rows, 5):
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=r, column=j, value=v)
            c.font = F
            if j in (2, 3) and isinstance(v, float):
                c.number_format = "0.0%"
    r = 6 + len(rows)
    ws.cell(row=r, column=1, value="Cross-check plan, per organ").font = FT
    r += 1
    for j, h in enumerate(["Organ", "3%/3mm", "2%/2mm", "Points above 10 % cut (3%/3mm)", "Organ CT voxels in box"], 1):
        ws.cell(row=r, column=j, value=h)
    style_header(ws, r, 5)
    for o, v in gp["3pct_3mm"]["per_organ"].items():
        r += 1
        v2 = gp["2pct_2mm"]["per_organ"][o]
        for j, x in enumerate([LABEL.get(o, o), v["pass"] if v["pass"] is not None else "no points",
                               v2["pass"] if v2["pass"] is not None else "no points", v["points_above_cutoff"],
                               v["organ_voxels"]], 1):
            c = ws.cell(row=r, column=j, value=x)
            c.font = F
            if j in (2, 3) and isinstance(x, float):
                c.number_format = "0.0%"
    ws.column_dimensions["A"].width = 30
    for j in range(2, 6):
        ws.column_dimensions[get_column_letter(j)].width = 20


# ------------------------------------------------------------------ heatmaps
def heatmaps(gantry, mean_pp, mean_rp, mets_pp, mets_rp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    BG, INK, INK2 = "#FBFBF8", "#14213D", "#52514E"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "font.size": 15,
                         "axes.titlesize": 17, "axes.titlecolor": INK})
    cols = [o for o in ORGANS if o != "HEART"]          # heart: no PortPy data
    ci = [ORGANS.index(o) for o in cols]
    rows = [f"{g:.0f}°" for g in gantry] + ["All beams"]
    add_total = lambda M: np.vstack([M[:, ci], M[:, ci].sum(0, keepdims=True)])
    P, R = add_total(mean_pp), add_total(mean_rp)

    def annotate(ax, M, fmt, dark_above):
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=13,
                        color="#FBFBF8" if abs(v) > dark_above else INK)

    # 1. the two matrices side by side, same colour scale
    vmax = max(P.max(), R.max())
    fig, ax = plt.subplots(1, 2, figsize=(20, 7.2))
    for a, M, t in ((ax[0], R, "pyRadPlan (matRad)"), (ax[1], P, "PortPy (Eclipse)")):
        im = a.imshow(M, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        annotate(a, M, lambda v: f"{v:.1f}", vmax * 0.55)
        a.set_xticks(range(len(cols)), [LABEL[o] for o in cols], rotation=30, ha="right")
        a.set_yticks(range(len(rows)), rows)
        a.axhline(len(gantry) - 0.5, color=INK, lw=2)
        a.set_title(t)
    fig.colorbar(im, ax=ax, fraction=0.025, label="mean organ dose from the beam (Gy)")
    fig.savefig(FIG / "fig_organ_beam_matrices.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2. difference heatmaps: Gy and %
    D = P - R
    with np.errstate(divide="ignore", invalid="ignore"):
        Dp = np.where(R >= 0.5, D / R * 100, np.nan)   # % of under 0.5 Gy is noise
    fig, ax = plt.subplots(1, 2, figsize=(21, 7.6), gridspec_kw={"wspace": 0.42})
    lim = np.nanmax(np.abs(D))
    im = ax[0].imshow(D, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    annotate(ax[0], D, lambda v: f"{v:+.2f}", lim * 0.6)
    ax[0].set_title("PortPy − pyRadPlan (Gy)")
    fig.colorbar(im, ax=ax[0], fraction=0.045)
    limp = min(np.nanmax(np.abs(Dp)), 30)
    im = ax[1].imshow(Dp, cmap="RdBu_r", norm=TwoSlopeNorm(0, -limp, limp), aspect="auto")
    for i in range(Dp.shape[0]):
        for j in range(Dp.shape[1]):
            v = Dp[i, j]
            ax[1].text(j, i, "–" if np.isnan(v) else f"{v:+.0f}%", ha="center", va="center", fontsize=13,
                       color="#FBFBF8" if (not np.isnan(v) and abs(v) > limp * 0.6) else INK)
    ax[1].set_title("relative to pyRadPlan (%); – = pyRadPlan dose under 0.5 Gy")
    fig.colorbar(im, ax=ax[1], fraction=0.045)
    for a in ax:
        a.set_xticks(range(len(cols)), [LABEL[o] for o in cols], rotation=30, ha="right")
        a.set_yticks(range(len(rows)), rows)
        a.axhline(len(gantry) - 0.5, color=INK, lw=2)
    fig.savefig(FIG / "fig_organ_beam_diff.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3. organ x metric difference heatmap
    mlist = METRICS
    Mdiff = np.array([[mets_pp[o][m] - mets_rp[o][m] for o in cols] for m in mlist])
    fig, a = plt.subplots(figsize=(13, 8))
    lim = np.nanmax(np.abs(Mdiff))
    im = a.imshow(Mdiff, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    annotate(a, Mdiff, lambda v: f"{v:+.1f}", lim * 0.6)
    a.set_xticks(range(len(cols)), [LABEL[o] for o in cols], rotation=30, ha="right")
    a.set_yticks(range(len(mlist)), [f"{m} ({'%' if m.startswith('V') else 'Gy'})" for m in mlist])
    a.set_title("PortPy − pyRadPlan, dose-volume metrics (organ parts inside PortPy's box)")
    fig.colorbar(im, ax=a, fraction=0.04, label="difference (Gy, or % points for Vx)")
    fig.savefig(FIG / "fig_organ_metric_diff.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return {"rows": rows, "cols": cols, "pyradplan": R.round(3).tolist(), "portpy": P.round(3).tolist(),
            "diff_gy": D.round(3).tolist(), "diff_pct": np.round(Dp, 1).tolist(),
            "metric_diff": {m: dict(zip(cols, np.round(Mdiff[i], 2).tolist())) for i, m in enumerate(mlist)}}


def main():
    import argparse
    global XL, FIG, CMPD, K, CTIDX, CORR, PATIENT, RX, NFX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_101")
    ap.add_argument("--out", default=None, help="default: results/ct_grid/<patient>")
    a = ap.parse_args()
    base = Path(a.out or ROOT / "results" / "ct_grid" / a.patient)
    XL, FIG, CMPD = base / "excel", base / "figures", base / "plan"
    cc = json.loads((CMPD / "plan.json").read_text())
    PATIENT, K, NFX = cc["patient"], cc["k"], int(cc["n_fractions"])
    RX = float(cc.get("prescription_gy") or RX)
    if cc.get("attenuation_m_per_mm") is not None:
        CORR.append(f"Correction: pyRadPlan beam attenuation m = {cc['attenuation_m_per_mm']} /mm instead of the generic "
                    "machine's 0.005066, fitted so pyRadPlan's depth dose matches PortPy's (TrueBeam) in soft tissue.")
    if cc.get("match_support"):
        CORR.append("Correction: pyRadPlan dose counted only where PortPy's dose from the same beam is non-zero. "
                    "PortPy's matrix has no dose from ~1 cm outside each field edge (no out-of-field scatter), "
                    "so both engines cover the same voxels.")
    FIG.mkdir(parents=True, exist_ok=True)
    d, gantry, vin = load()
    o, s = d["origin"], d["spacing"]
    CTIDX, shape = d["ct_voxels"], tuple(d["ct_shape"])     # rows = CT voxels inside PortPy's box

    def xyz(n):
        kz, jy, ix = np.unravel_index(CTIDX[n], shape)
        return (o[0] + ix * s[0], o[1] + jy * s[1], o[2] + kz * s[2])
    Rp, Pf, Ps = d["pyradplan"].astype(float), d["portpy_full"].astype(float), d["portpy_sparse"].astype(float)
    XL.mkdir(parents=True, exist_ok=True)
    wb_rp, mean_rp, _, mets_rp = engine_workbook("pyRadPlan (matRad)", Rp, gantry, vin, Rp.sum(1))
    wb_rp.save(XL / "organ_beam_dose_pyRadPlan.xlsx")
    wb_pp, mean_pp, _, mets_pp = engine_workbook("PortPy (Eclipse, full matrix)", Pf, gantry, vin, Pf.sum(1))
    wb_pp.save(XL / "organ_beam_dose_PortPy.xlsx")
    mean_sp = np.column_stack([per_beam(Ps, vin[o_])[0] for o_ in ORGANS])
    allv = np.unique(np.concatenate([vin[o_] for o_ in ORGANS if len(vin[o_])]))
    member = {o_: set(vin[o_].tolist()) for o_ in ORGANS}
    comparison_workbook(gantry, mean_pp, mean_rp, mets_pp, mets_rp, mean_sp,
                        vox_data=(allv, xyz, member, Rp.sum(1), Pf.sum(1))).save(XL / "organ_beam_dose_comparison.xlsx")
    res = heatmaps(gantry, mean_pp, mean_rp, mets_pp, mets_rp)
    (CMPD / "organ_beam.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
