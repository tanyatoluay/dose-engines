"""DICOM input: CT + RTSTRUCT + RTPLAN -> dose influence matrix (open-source engine) -> H5.

    from rt_agent.dicom import prepare_patient
    h5_path = prepare_patient("path/to/dicom_folder", "data/dicom_cache/patient.h5")

The H5 file is the hand-off to the planning backend (`backends/dicom_backend.py`),
which optimizes beamlet intensities on it exactly like the PortPy backend does on
PortPy's Eclipse-derived matrices.
"""
from .importer import DicomStudy, scan_dicom
from .dose_engine import compute_and_save, prepare_patient

__all__ = ["DicomStudy", "scan_dicom", "compute_and_save", "prepare_patient"]
