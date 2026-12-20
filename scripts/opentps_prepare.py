"""Inputs for OpenTPS's collapsed-cone (CCC) photon engine, from our pipeline (main venv).

    .venv/bin/python scripts/opentps_prepare.py --patient Lung_Patient_51

Writes data/opentps/<patient>/inputs.npz for scripts/opentps_ccc_dose.py (OpenTPS venv):
  hu_zyx, origin_xyz, spacing_xyz   the DICOM CT (PortPy's HU array, the DICOM's geometry: the
                                    same CT, see ct_grid.dicom_ct_geometry), cropped to the body's
                                    bounding box in x/y and to the comparison voxels +- z_margin in z
  body_zyx                          PortPy's BODY mask on the same crop (densities outside -> air,
                                    like pyRadPlan's "couch ignored")
  crop_lo_zyx, full_shape_zyx       where the crop sits in the full CT
  ct_voxels                         the comparison voxels (flat indices into the FULL CT), as in
                                    compare_dose_matrices / ct_grid_plan
  gantry_deg, couch_deg, collimator_deg, isocenter_mm   from the RTPLAN
  portpy_beamlets                   PortPy table (beam_id, gantry, local_id, x, y, w, h mm)
Research use only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rt_agent.dicom.ct_grid import dicom_ct_geometry, portpy_on_dicom_grid  # noqa: E402
from rt_agent.dicom.importer import scan_dicom  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_51")
    ap.add_argument("--z-margin-mm", type=float, default=60.0)
    ap.add_argument("--xy-margin-mm", type=float, default=10.0)
    a = ap.parse_args()
    P = a.patient
    pdir, ddir, mdir = ROOT / "data" / "data" / P, ROOT / "data" / "dicom" / P, ROOT / "data" / "matrices" / P
    out = ROOT / "data" / "opentps" / P
    out.mkdir(parents=True, exist_ok=True)

    geom = dicom_ct_geometry(ddir)
    shape = tuple(geom["shape_zyx"])
    with h5py.File(pdir / "CT_Data.h5") as f:
        hu = f["ct_hu_3d"][:]
    with h5py.File(pdir / "StructureSet_Data.h5") as f:
        body = f["BODY"][:].astype(bool)
    if hu.shape != shape or body.shape != shape:
        raise RuntimeError(f"PortPy CT {hu.shape} / BODY {body.shape} != DICOM CT {shape}")
    sel = portpy_on_dicom_grid(pdir, geom)["ct_voxels"]

    sp = np.asarray(geom["spacing_xyz"], float)
    kz = np.unravel_index(sel, shape)[0]
    mz = int(np.ceil(a.z_margin_mm / sp[2]))
    z0, z1 = max(int(kz.min()) - mz, 0), min(int(kz.max()) + mz + 1, shape[0])
    zz, yy, xx = np.nonzero(body[z0:z1])
    my, mx = int(np.ceil(a.xy_margin_mm / sp[1])), int(np.ceil(a.xy_margin_mm / sp[0]))
    y0, y1 = max(int(yy.min()) - my, 0), min(int(yy.max()) + my + 1, shape[1])
    x0, x1 = max(int(xx.min()) - mx, 0), min(int(xx.max()) + mx + 1, shape[2])
    _, sy, sx = np.unravel_index(sel, shape)
    if sy.min() < y0 or sy.max() >= y1 or sx.min() < x0 or sx.max() >= x1:
        raise RuntimeError("comparison voxels fall outside the body crop")
    crop = (slice(z0, z1), slice(y0, y1), slice(x0, x1))

    plan = scan_dicom(ddir).read_plan()
    beams = plan.beams
    with h5py.File(mdir / "A_portpy.h5") as f:
        names = ["beam_id", "gantry_deg", "local_id", "x_mm", "y_mm", "width_mm", "height_mm"]
        tab = np.column_stack([f[f"beamlets/{n}"][:] for n in names])
    for b in beams:
        if not (np.abs(tab[:, 1] - b.gantry_deg) < 0.5).any():
            raise RuntimeError(f"RTPLAN beam at gantry {b.gantry_deg} has no PortPy beamlets")

    origin = np.asarray(geom["origin_xyz"], float) + np.array([x0, y0, z0]) * sp
    np.savez_compressed(out / "inputs.npz", hu_zyx=hu[crop].astype(np.int16), body_zyx=body[crop],
                        origin_xyz=origin, spacing_xyz=sp, crop_lo_zyx=np.array([z0, y0, x0]),
                        full_shape_zyx=np.array(shape), ct_voxels=sel,
                        gantry_deg=np.array([b.gantry_deg for b in beams]),
                        couch_deg=np.array([b.couch_deg for b in beams]),
                        collimator_deg=np.array([b.collimator_deg for b in beams]),
                        isocenter_mm=np.array([b.isocenter_mm for b in beams], float), portpy_beamlets=tab)
    print(f"{P}: CT crop z {z0}:{z1}, y {y0}:{y1}, x {x0}:{x1} -> {hu[crop].shape} of {shape}; "
          f"{len(sel)} comparison voxels; {len(beams)} beams, {len(tab)} PortPy beamlets -> {out / 'inputs.npz'}")


if __name__ == "__main__":
    main()
