"""Write a PortPy patient as a DICOM set (CT series + RTSTRUCT + RTPLAN).

This is test input for the DICOM backend: it gives a realistic lung patient in
the same format a TPS export would have, and lets the open-source dose engine be
compared with the Eclipse-derived PortPy data for the same anatomy and beams.

    python scripts/make_test_dicom.py --patient Lung_Patient_3 --out data/dicom/Lung_Patient_3
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import h5py
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset, Dataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

ROOT = Path(__file__).resolve().parent.parent
CT_SOP = "1.2.840.10008.5.1.4.1.1.2"
RTPLAN_SOP = "1.2.840.10008.5.1.4.1.1.481.5"


def _base(sop_class: str, sop_uid: str, modality: str, study_uid: str, series_uid: str,
          frame_uid: str, patient_id: str) -> FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    today = datetime.date.today().strftime("%Y%m%d")
    ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = sop_class, sop_uid, modality
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
    ds.PatientName, ds.PatientID = patient_id, patient_id
    ds.PatientBirthDate, ds.PatientSex = "", ""
    ds.StudyDate = ds.SeriesDate = today
    ds.StudyTime = ds.SeriesTime = "120000"
    ds.StudyID, ds.SeriesNumber = "1", 1
    ds.Manufacturer = "rt_agent test export (from PortPy)"
    ds.PatientPosition = "HFS"
    return ds


def write_ct(ct_hu: np.ndarray, origin, spacing, out: Path, uids: dict, patient_id: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = ct_hu.shape
    for k in range(nz):
        ds = _base(CT_SOP, generate_uid(), "CT", uids["study"], uids["ct_series"], uids["frame"], patient_id)
        z = origin[2] + k * spacing[2]
        ds.ImagePositionPatient = [float(origin[0]), float(origin[1]), float(z)]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [float(spacing[1]), float(spacing[0])]   # row spacing (y), column spacing (x)
        ds.SliceThickness = float(spacing[2])
        ds.SliceLocation = float(z)
        ds.InstanceNumber = k + 1
        ds.Rows, ds.Columns = ny, nx
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope, ds.RescaleType = 0, 1, "HU"
        ds.PixelData = ct_hu[k].astype(np.int16).tobytes()
        ds.save_as(out / f"CT.{k + 1:04d}.dcm", enforce_file_format=True)


def write_rtstruct(ct_dir: Path, masks: dict[str, np.ndarray], out_file: Path) -> None:
    from rt_utils import RTStructBuilder
    rs = RTStructBuilder.create_new(dicom_series_path=str(ct_dir))
    # rt-utils indexes masks as (rows, cols, slices) in the order it sorted the series.
    # Our slices are written with increasing z, which is also rt-utils' order (checked
    # by the round trip in the DICOM backend tests).
    for name, m in masks.items():
        if m.any():
            rs.add_roi(mask=np.transpose(m.astype(bool), (1, 2, 0)), name=name,
                       approximate_contours=False)
    rs.save(str(out_file))


def write_rtplan(out_file: Path, uids: dict, patient_id: str, beams: list[dict],
                 rx_gy: float, n_fx: int) -> None:
    ds = _base(RTPLAN_SOP, generate_uid(), "RTPLAN", uids["study"], generate_uid(), uids["frame"], patient_id)
    ds.RTPlanLabel, ds.RTPlanName, ds.RTPlanGeometry = "LUNG_IMRT", "LUNG_IMRT", "PATIENT"
    ds.RTPlanDate, ds.RTPlanTime = ds.StudyDate, "120000"

    ref = Dataset()
    ref.DoseReferenceNumber, ref.DoseReferenceStructureType = 1, "SITE"
    ref.DoseReferenceDescription, ref.DoseReferenceType = "PTV", "TARGET"
    ref.TargetPrescriptionDose = float(rx_gy)
    ds.DoseReferenceSequence = Sequence([ref])

    fg = Dataset()
    fg.FractionGroupNumber, fg.NumberOfFractionsPlanned = 1, int(n_fx)
    fg.NumberOfBeams, fg.NumberOfBrachyApplicationSetups = len(beams), 0
    fg.ReferencedBeamSequence = Sequence()
    for i, _ in enumerate(beams, start=1):
        rb = Dataset(); rb.ReferencedBeamNumber = i
        fg.ReferencedBeamSequence.append(rb)
    ds.FractionGroupSequence = Sequence([fg])

    ds.BeamSequence = Sequence()
    for i, b in enumerate(beams, start=1):
        bs = Dataset()
        bs.BeamNumber, bs.BeamName = i, f"G{int(b['gantry_angle']):03d}"
        bs.BeamType, bs.RadiationType, bs.TreatmentDeliveryType = "STATIC", "PHOTON", "TREATMENT"
        bs.TreatmentMachineName = b.get("machine_name", "LINAC")
        bs.SourceAxisDistance = float(b.get("SAD_mm", 1000))
        bs.NumberOfWedges = bs.NumberOfCompensators = bs.NumberOfBoli = bs.NumberOfBlocks = 0
        bs.NumberOfControlPoints = 1
        cp = Dataset()
        cp.ControlPointIndex = 0
        cp.NominalBeamEnergy = float(b.get("energy_MV", 6))
        cp.GantryAngle = float(b["gantry_angle"])
        cp.GantryRotationDirection = "NONE"
        cp.BeamLimitingDeviceAngle = float(b.get("collimator_angle", 0))
        cp.PatientSupportAngle = float(b.get("couch_angle", 0))
        iso = b["iso_center"]
        cp.IsocenterPosition = [float(iso["x_mm"]), float(iso["y_mm"]), float(iso["z_mm"])]
        cp.CumulativeMetersetWeight = 0.0
        bs.ControlPointSequence = Sequence([cp])
        ds.BeamSequence.append(bs)
    ds.save_as(out_file, enforce_file_format=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_3")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "data"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--rx-gy", type=float, default=60.0)
    ap.add_argument("--fractions", type=int, default=30)
    a = ap.parse_args()

    src = Path(a.data_dir) / a.patient
    out = Path(a.out) if a.out else ROOT / "data" / "dicom" / a.patient
    meta = json.loads((src / "CT_MetaData.json").read_text())
    with h5py.File(src / "CT_Data.h5") as f:
        ct = f["ct_hu_3d"][:]
    structs = [s["name"] for s in json.loads((src / "StructureSet_MetaData.json").read_text())]
    with h5py.File(src / "StructureSet_Data.h5") as f:
        masks = {n: f[n][:] for n in structs if n in f}
    beam_ids = json.loads((src / "PlannerBeams.json").read_text())["IDs"]
    beams = [json.loads((src / "Beams" / f"Beam_{i}_MetaData.json").read_text()) for i in beam_ids]

    patient_id = a.patient + "_DICOM"
    uids = {"study": generate_uid(), "ct_series": generate_uid(), "frame": generate_uid()}
    write_ct(ct, meta["origin_xyz_mm"], meta["resolution_xyz_mm"], out / "CT", uids, patient_id)
    write_rtstruct(out / "CT", masks, out / "RS.dcm")
    write_rtplan(out / "RP.dcm", uids, patient_id, beams, a.rx_gy, a.fractions)
    print(f"wrote {ct.shape[0]} CT slices, {len(masks)} structures, {len(beams)} beams -> {out}")


if __name__ == "__main__":
    main()
