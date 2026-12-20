"""Find and read the DICOM objects of one patient: CT series, RTSTRUCT and RTPLAN.

A DICOM export (CD, PACS download, TPS export) usually nests files in
subfolders and may contain several series. `scan_dicom` walks the folder tree,
groups files by modality and picks a consistent set:

  * the CT series referenced by the RTSTRUCT (else the series with most slices)
  * the RTSTRUCT on that CT's frame of reference
  * the RTPLAN on that frame of reference (optional: beams can come from the config)

CT and contours are loaded with pyRadPlan's importer; the RTPLAN is parsed here,
because only the beam geometry and the prescription are needed.
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom

log = logging.getLogger(__name__)

# Canonical structure names used by the protocol and the scorecard, with common
# spellings in clinical exports. Matching ignores case, spaces, '_' and '-'.
DEFAULT_STRUCTURE_ALIASES: dict[str, list[str]] = {
    "PTV": ["PTV", "PTV_60", "PTV60", "PTV_6000", "PTV_HIGH", "PTV1"],
    "GTV": ["GTV", "GTV_1", "GTV_P", "GTVP", "IGTV", "GTV_PRIMARY"],
    "CORD": ["CORD", "SPINALCORD", "SPINAL_CORD", "SPINAL CORD", "SC"],
    "ESOPHAGUS": ["ESOPHAGUS", "OESOPHAGUS", "ESOPH", "ESOPHAGUS_NOS"],
    "HEART": ["HEART", "HEART_NOS", "PERICARDIUM"],
    "LUNG_L": ["LUNG_L", "LUNG_LT", "LT_LUNG", "LEFT_LUNG", "LUNG_LEFT", "LLUNG"],
    "LUNG_R": ["LUNG_R", "LUNG_RT", "RT_LUNG", "RIGHT_LUNG", "LUNG_RIGHT", "RLUNG"],
    "LUNGS": ["LUNGS", "LUNG_TOTAL", "TOTAL_LUNG", "LUNG_BILATERAL", "LUNGS_BILAT"],
    # the clinic's own lungs-minus-GTV(s) contour wins over our (LUNG_L | LUNG_R) - GTV
    "LUNGS_NOT_GTV": ["LUNGS_NOT_GTV", "LUNGS-GTV", "LUNG_NOT_GTV", "LUNGS_MINUS_GTV"],
    "BODY": ["BODY", "EXTERNAL", "OUTLINE", "SKIN", "PATIENT", "BODY_CONTOUR"],
}


def _norm(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", name).upper()


def canonical_names(roi_names: list[str],
                    aliases: dict[str, list[str]] | None = None) -> dict[str, str]:
    """Map canonical name -> ROI name found in the RTSTRUCT (first match wins)."""
    aliases = {**DEFAULT_STRUCTURE_ALIASES, **(aliases or {})}
    by_norm = {}
    for r in roi_names:
        by_norm.setdefault(_norm(r), r)
    out = {}
    for canon, spellings in aliases.items():
        for s in [canon, *spellings]:
            if _norm(s) in by_norm:
                out[canon] = by_norm[_norm(s)]
                break
    return out


@dataclass
class BeamSpec:
    gantry_deg: float
    couch_deg: float = 0.0
    collimator_deg: float = 0.0
    isocenter_mm: tuple[float, float, float] | None = None   # patient (DICOM) coordinates
    energy_mv: float = 6.0
    name: str = ""


@dataclass
class PlanSpec:
    beams: list[BeamSpec]
    prescription_gy: float | None = None
    n_fractions: int | None = None
    label: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class DicomStudy:
    root: Path
    ct_files: list[Path]
    rtstruct_file: Path | None
    rtplan_file: Path | None
    patient_id: str = ""
    rtdose_file: Path | None = None   # e.g. the clinical/benchmark dose of the RTPLAN
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ plan
    def read_plan(self, arc_spacing_deg: float = 20.0) -> PlanSpec | None:
        return parse_rtplan(self.rtplan_file, arc_spacing_deg) if self.rtplan_file else None

    def roi_names(self) -> list[str]:
        if not self.rtstruct_file:
            return []
        ds = pydicom.dcmread(self.rtstruct_file, stop_before_pixels=True)
        return [r.ROIName for r in getattr(ds, "StructureSetROISequence", [])]

    # ------------------------------------------------------ CT + contours
    def load_ct_cst(self):
        """Load CT and structures with pyRadPlan. Its importer only reads one flat
        folder, so the selected files are linked into a temporary folder first."""
        from pyRadPlan.io import DicomHandler
        if not self.rtstruct_file:
            raise ValueError(f"No RTSTRUCT found under {self.root}; contours are required for planning.")
        with tempfile.TemporaryDirectory(prefix="rt_agent_dicom_") as tmp:
            for i, f in enumerate(self.ct_files):
                _link(f, Path(tmp) / f"CT_{i:05d}.dcm")
            _link(self.rtstruct_file, Path(tmp) / "RS.dcm")
            h = DicomHandler(tmp)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ct = h.load_ct()
                cst = h.load_cst(ct)
        return ct, cst


def _link(src: Path, dst: Path) -> None:
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:  # e.g. file systems without symlinks
        import shutil
        shutil.copy2(src, dst)


def scan_dicom(root: str | os.PathLike) -> DicomStudy:
    """Walk `root` recursively and pick one consistent CT / RTSTRUCT / RTPLAN set."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
    ct_series: dict[str, list[tuple[float, Path]]] = {}
    ct_frame: dict[str, str] = {}
    structs, plans, doses = [], [], []
    patient_ids = set()
    for p in files:
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True)
        except Exception:
            continue
        mod = getattr(ds, "Modality", "")
        if getattr(ds, "PatientID", ""):
            patient_ids.add(str(ds.PatientID))
        if mod == "CT":
            uid = str(ds.SeriesInstanceUID)
            z = float(ds.ImagePositionPatient[2]) if "ImagePositionPatient" in ds else 0.0
            ct_series.setdefault(uid, []).append((z, p))
            ct_frame[uid] = str(getattr(ds, "FrameOfReferenceUID", ""))
        elif mod == "RTSTRUCT":
            structs.append((p, ds))
        elif mod == "RTPLAN":
            plans.append((p, ds))
        elif mod == "RTDOSE":
            doses.append((p, ds))
    if not ct_series:
        raise ValueError(f"No CT images found under {root}.")

    notes = []
    rs_file, ct_uid = None, None
    for p, ds in structs:  # prefer an RTSTRUCT that references one of the CT series
        try:
            ref = ds.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0] \
                .RTReferencedSeriesSequence[0].SeriesInstanceUID
        except (AttributeError, IndexError):
            ref = None
        if ref in ct_series:
            rs_file, ct_uid = p, str(ref)
            break
    if ct_uid is None:
        ct_uid = max(ct_series, key=lambda u: len(ct_series[u]))
        if structs:
            frame = ct_frame[ct_uid]
            match = [p for p, ds in structs if _frame_of(ds) == frame]
            rs_file = match[0] if match else structs[0][0]
            if not match:
                notes.append("RTSTRUCT does not reference the selected CT series; using it anyway.")
    if len(ct_series) > 1:
        notes.append(f"{len(ct_series)} CT series found; using {ct_uid} ({len(ct_series[ct_uid])} slices).")
    if len(structs) > 1:
        notes.append(f"{len(structs)} RTSTRUCT files found; using {rs_file.name}.")

    frame = ct_frame[ct_uid]
    plan_file = None
    if plans:
        same = [p for p, ds in plans if _frame_of(ds) in ("", frame)]
        plan_file = (same or [plans[0][0]])[0]
        if len(plans) > 1:
            notes.append(f"{len(plans)} RTPLAN files found; using {plan_file.name}.")

    dose_file = None
    if doses:
        plan_uid = str(pydicom.dcmread(plan_file, stop_before_pixels=True).SOPInstanceUID) if plan_file else None
        refs = [p for p, ds in doses
                if plan_uid and any(str(r.ReferencedSOPInstanceUID) == plan_uid
                                    for r in getattr(ds, "ReferencedRTPlanSequence", []))]
        dose_file = (refs or [p for p, ds in doses if _frame_of(ds) in ("", frame)] or [None])[0]
        if dose_file is None:
            notes.append("RTDOSE found but not on the CT's frame of reference; ignored.")

    ct_files = [p for _, p in sorted(ct_series[ct_uid], key=lambda t: t[0])]
    pid = sorted(patient_ids)[0] if patient_ids else root.name
    for n in notes:
        log.warning(n)
    return DicomStudy(root, ct_files, rs_file, plan_file, patient_id=pid, notes=notes, rtdose_file=dose_file)


def _frame_of(ds) -> str:
    if "FrameOfReferenceUID" in ds:
        return str(ds.FrameOfReferenceUID)
    try:
        return str(ds.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID)
    except (AttributeError, IndexError):
        return ""


def parse_rtplan(path: str | os.PathLike, arc_spacing_deg: float = 20.0) -> PlanSpec:
    """Beam geometry and prescription from an RTPLAN.

    Static (IMRT/3D) beams become one beam each. Arcs (VMAT) are approximated by
    static beams every `arc_spacing_deg` along the arc, since the optimizer here is
    fluence-based IMRT. SETUP beams are skipped."""
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    spec = PlanSpec(beams=[], label=str(getattr(ds, "RTPlanLabel", "")))
    for b in getattr(ds, "BeamSequence", []):
        if str(getattr(b, "TreatmentDeliveryType", "TREATMENT")).upper() == "SETUP":
            continue
        if str(getattr(b, "RadiationType", "PHOTON")).upper() != "PHOTON":
            spec.warnings.append(f"Beam {getattr(b, 'BeamName', '?')}: radiation type "
                                 f"{b.RadiationType} is not supported, skipped.")
            continue
        cps = list(getattr(b, "ControlPointSequence", []))
        if not cps:
            continue
        cp0 = cps[0]
        iso = tuple(float(v) for v in cp0.IsocenterPosition) if "IsocenterPosition" in cp0 else None
        energy = float(getattr(cp0, "NominalBeamEnergy", 6) or 6)
        couch = float(getattr(cp0, "PatientSupportAngle", 0) or 0)
        coll = float(getattr(cp0, "BeamLimitingDeviceAngle", 0) or 0)
        name = str(getattr(b, "BeamName", "") or getattr(b, "BeamNumber", ""))
        direction = str(getattr(cp0, "GantryRotationDirection", "NONE")).upper()
        if direction in ("CW", "CC") and len(cps) > 1:
            g0 = float(cp0.GantryAngle)
            g1 = float(next(cp.GantryAngle for cp in reversed(cps) if "GantryAngle" in cp))
            span = (g1 - g0) % 360 if direction == "CW" else (g0 - g1) % 360
            n = max(1, int(round(span / arc_spacing_deg)))
            sign = 1 if direction == "CW" else -1
            for k in range(n):
                g = (g0 + sign * (k + 0.5) * span / n) % 360
                spec.beams.append(BeamSpec(round(g, 1), couch, coll, iso, energy, f"{name}_arc{k}"))
            spec.warnings.append(f"Arc '{name}' ({span:.0f} deg) approximated by {n} static beams.")
        else:
            spec.beams.append(BeamSpec(float(cp0.GantryAngle), couch, coll, iso, energy, name))

    for ref in getattr(ds, "DoseReferenceSequence", []):
        if "TargetPrescriptionDose" in ref:
            spec.prescription_gy = float(ref.TargetPrescriptionDose)
            break
    fgs = list(getattr(ds, "FractionGroupSequence", []))
    if fgs:
        fg = fgs[0]
        if "NumberOfFractionsPlanned" in fg:
            spec.n_fractions = int(fg.NumberOfFractionsPlanned)
        if spec.prescription_gy is None and spec.n_fractions:
            beam_doses = [float(rb.BeamDose) for rb in getattr(fg, "ReferencedBeamSequence", []) if "BeamDose" in rb]
            if beam_doses:
                spec.prescription_gy = round(sum(beam_doses) * spec.n_fractions, 3)
                spec.warnings.append("Prescription taken from the sum of beam doses (no TargetPrescriptionDose).")
    isos = {b.isocenter_mm for b in spec.beams}
    if len(isos) > 1:
        spec.warnings.append(f"{len(isos)} different isocenters in the plan; each beam keeps its own.")
    if not spec.beams:
        spec.warnings.append("RTPLAN contains no usable photon treatment beams.")
    return spec


def read_rtdose_on_grid(path, origin_xyz, spacing_xyz, shape_zyx) -> np.ndarray:
    """RTDOSE resampled (trilinear) onto a regular grid given by voxel-centre origin,
    spacing and shape (numpy z, y, x). Returns total dose in Gy; 0 outside the RTDOSE box.
    Assumes axis-aligned images (ImageOrientationPatient = identity), as TPS doses are."""
    from scipy.interpolate import RegularGridInterpolator
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32) * float(ds.DoseGridScaling)
    if arr.ndim == 2:
        arr = arr[None]
    iop = [round(float(v)) for v in ds.ImageOrientationPatient]
    if iop != [1, 0, 0, 0, 1, 0]:
        raise ValueError(f"RTDOSE orientation {iop} not supported")
    x0, y0, z0 = (float(v) for v in ds.ImagePositionPatient)
    dy, dx = (float(v) for v in ds.PixelSpacing)
    off = np.asarray(ds.GridFrameOffsetVector, float)
    zs = off if (off[0] != 0 and abs(off[0] - z0) < 1e-3) else z0 + off   # absolute or relative form
    ys = y0 + dy * np.arange(arr.shape[1])
    xs = x0 + dx * np.arange(arr.shape[2])
    if zs[0] > zs[-1]:
        zs, arr = zs[::-1], arr[::-1]
    f = RegularGridInterpolator((zs, ys, xs), arr, bounds_error=False, fill_value=0.0)
    nz, ny, nx = shape_zyx
    gz = origin_xyz[2] + spacing_xyz[2] * np.arange(nz)
    gy = origin_xyz[1] + spacing_xyz[1] * np.arange(ny)
    gx = origin_xyz[0] + spacing_xyz[0] * np.arange(nx)
    Y, X = np.meshgrid(gy, gx, indexing="ij")
    pts = np.stack([np.zeros(Y.size), Y.ravel(), X.ravel()], axis=1)
    out = np.zeros(shape_zyx, np.float32)
    for k, z in enumerate(gz):   # slice by slice: a CT-resolution grid has tens of millions of voxels
        if z < zs[0] - 1e-6 or z > zs[-1] + 1e-6:
            continue
        pts[:, 0] = z
        out[k] = f(pts).reshape(ny, nx)
    return out


def default_beams(n: int = 7, start: float = 0.0, isocenter=None, energy_mv: float = 6.0) -> list[BeamSpec]:
    """Equi-spaced coplanar beams, for when there is no RTPLAN."""
    return [BeamSpec(float((start + k * 360.0 / n) % 360), 0.0, 0.0, isocenter, energy_mv, f"G{k}")
            for k in range(n)]


__all__ = ["BeamSpec", "PlanSpec", "DicomStudy", "scan_dicom", "parse_rtplan",
           "canonical_names", "default_beams", "read_rtdose_on_grid", "DEFAULT_STRUCTURE_ALIASES"]
