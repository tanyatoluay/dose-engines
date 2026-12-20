"""OpenTPS collapsed-cone convolution (CCC) photon beamlets on PortPy's beamlet lattice.

Runs in the OpenTPS environment (external/otps-venv, Python 3.12), NOT the main venv:

    external/otps-venv/bin/python scripts/opentps_ccc_dose.py --patient Lung_Patient_51
    external/otps-venv/bin/python scripts/opentps_ccc_dose.py --patient Lung_Patient_51 --beams 180 --alignment

Input: data/opentps/<patient>/inputs.npz (scripts/opentps_prepare.py). The CT and BEV geometry are
written with OpenTPS's own CCCdoseEngineIO (writeCT, getRotatedVersors, writeBeamletInFile); the
engine's output indices are converted here (OpenTPS's reader mirrors x and y, see read_batch), and the engine is OpenTPS's CCC_DoseEngine compiled for this machine
(external/ccc_build). Unlike pyRadPlan, the engine takes rectangular beamlets, so each PortPy beamlet
(2.5 x 5 mm at the isocentre) is ONE CCC beamlet with the same centre and size.

PortPy BEV (x, y) -> CCC aperture (xp, yp) = (flip[0] * x, flip[1] * y). --alignment computes the
beamlets of one beam on a symmetric lattice one beamlet wider on every side, so every axis sign and
a one-beamlet shift can be tested from one run (scripts/opentps_compare.py --alignment).

Output, per beam: data/opentps/<patient>/[alignment_]A_ccc_G<gantry>.npz, a sparse matrix (CSC) of
the comparison voxels x beamlets (beam-local PortPy order, local_id), in the engine's own units
(dose per unit beamlet weight; doses below 0.5 % of each beamlet's maximum are cut by the engine).
Densities (--calibration):
  portpy   PortPy's own HU -> relative density (portpy.ai.preprocess.beamlet_preprocess_utils.compute_rpl_high_res):
           rho = clip((clip(HU, -1000, 3071) + 1000) / 1000, 0, 3), and 0 outside the BODY. Eclipse's own scanner
           calibration is not in PortPy's data, so this is the closest PortPy-defined match.
           Matrices in data/opentps/<patient>/portpy_density/.
  opentps  OpenTPS's default CT calibration (MCsquare UCL_Toshiba), outside the BODY -> air (HU -1024).
           Matrices in data/opentps/<patient>/.
Research use only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "external" / "ccc_build" / "CCC_DoseEngine"
# Same source, with the truncation and angular sampling read from the environment (CCC_RSAFE, CCC_CUTOFF,
# CCC_NPHI, CCC_NTHETA; defaults = the original constants), and a lung density exponent for the kernel path
# (CCC_LATEXP sideways, CCC_DEPEXP along the beam; default 1 = original), fitted to imitate AAA. See scripts/opentps_tune.py.
ENGINE_TUNED = ROOT / "external" / "ccc_tuned" / "CCC_DoseEngine"

from opentps.core.data.images import CTImage  # noqa: E402
from opentps.core.io import CCCdoseEngineIO as IO  # noqa: E402
from opentps.core.io.scannerReader import readScanner  # noqa: E402
from opentps.core.processing.doseCalculation.doseCalculationConfig import DoseCalculationConfig  # noqa: E402

KERNELS = (Path(IO.__file__).resolve().parents[1] / "processing" / "doseCalculation" / "photons" / "Kernels_differentFluence")
SAD_CM = 100.0


def write_kernel_paths(path: Path, spectrum=None):
    """As CCCDoseCalculator.createKernelFilePath. spectrum: 14 energy-bin fluences replacing fluence.bin."""
    with open(path, "w") as f:
        for name in sorted(os.listdir(KERNELS)):
            s = name.split(".")
            src = KERNELS / name
            if name == "fluence.bin" and spectrum is not None:
                src = path.parent / "fluence.bin"
                np.asarray(spectrum, np.float32).tofile(src)
            f.write((s[0] if s[-1] == "txt" else "kernel_" + s[0]) + "\n")
            f.write(str(src) + "\n")


CALIBRATION = {"portpy": "PortPy: rho = clip((clip(HU, -1000, 3071) + 1000) / 1000, 0, 3), 0 outside BODY",
               "opentps": "OpenTPS default (MCsquare UCL_Toshiba), outside BODY -> air"}


def density_ct(d, calibration: str = "opentps") -> CTImage:
    hu = d["hu_zyx"].astype(np.float32)
    if calibration == "portpy":                                # exactly PortPy's compute_rpl_high_res
        rho = np.clip((np.clip(hu, -1000.0, 3071.0) + 1000.0) / 1000.0, 0.0, 3.0)
        rho[~d["body_zyx"]] = 0.0
        rho = rho.astype(np.float32)
    elif calibration == "opentps":
        cal = readScanner(DoseCalculationConfig().scannerFolder)
        hu[~d["body_zyx"]] = -1024.0                           # outside the body (couch) -> air
        rho = np.interp(hu, cal._PiecewiseHU2Density__hu, cal._PiecewiseHU2Density__densities).astype(np.float32)
    else:
        raise ValueError(calibration)
    return CTImage(imageArray=np.ascontiguousarray(rho.transpose(2, 1, 0)),     # OpenTPS: (x, y, z)
                   origin=np.asarray(d["origin_xyz"], float), spacing=np.asarray(d["spacing_xyz"], float))


def read_batch(path: Path, header) -> tuple[list, list]:
    """Engine output -> per beamlet (OpenTPS flat F-order index over (x, y, z), values)."""
    buf = Path(path).read_bytes()
    n = int(np.frombuffer(buf, np.int32, 1, 0)[0])
    pos, idx, val = 4, [], []
    for _ in range(n):
        prop = np.frombuffer(buf, np.int32, 5, pos)
        pos += 20
        m = int(prop[-1])
        ii = np.frombuffer(buf, np.int32, m, pos)
        pos += 4 * m
        vv = np.frombuffer(buf, np.float32, m, pos)
        pos += 4 * m
        # Engine grid: x = OpenTPS y, y = OpenTPS x (CCCdoseEngineIO.writeCT swaps them), flat index
        # ex + X * (ey + Y * ez). OpenTPS's own reader (changeOfCoordinates) then also reverses x and y,
        # which on our CT put the dose at the mirror image about the CT centre; this does not.
        nx_, ny_, _ = header["Size"]                            # OpenTPS order (read_header swaps back)
        ii = ii.astype(np.int64)
        oy, rest = ii % ny_, ii // ny_
        ox, oz = rest % nx_, rest // nx_
        idx.append(ox + nx_ * (oy + ny_ * oz))                  # F-order over OpenTPS (x, y, z)
        val.append(vv.copy())
    return idx, val


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_51")
    ap.add_argument("--beams", type=float, nargs="*", default=None, help="gantry angles (default: all)")
    ap.add_argument("--flip", type=int, nargs=2, default=[1, 1])
    ap.add_argument("--alignment", action="store_true", help="symmetric, one-beamlet-wider lattice (see docstring)")
    ap.add_argument("--jobs", type=int, default=7, help="engine processes in parallel")
    ap.add_argument("--calibration", choices=sorted(CALIBRATION), default="portpy", help="HU -> density (see docstring)")
    ap.add_argument("--model", default=None,
                    help="beam-model JSON (scripts/opentps_tune.py): spectrum + engine settings; uses the tuned engine")
    ap.add_argument("--rsafe", type=float, default=None, help="tuned engine: dose-mask margin, cm (original 2.0)")
    ap.add_argument("--cutoff", type=float, default=None, help="tuned engine: dose cutoff fraction (original 0.005)")
    ap.add_argument("--nphi", type=int, default=None, help="tuned engine: azimuthal angles (original 12)")
    ap.add_argument("--ntheta", type=int, default=None, help="tuned engine: polar angles (original 6)")
    ap.add_argument("--latexp", type=float, default=None,
                    help="tuned engine: density exponent for the sideways kernel path in lung (rho < 1; original 1)")
    ap.add_argument("--depexp", type=float, default=None,
                    help="tuned engine: density exponent for the along-beam kernel path in lung (original 1)")
    ap.add_argument("--spectrum", type=float, nargs=14, default=None, help="14 energy-bin fluences (tuned run)")
    ap.add_argument("--open-only", action="store_true",
                    help="save only the open-field dose per beam (all beamlets at weight 1): O_ccc_G<g>.npy")
    ap.add_argument("--tag", default=None, help="output subfolder for a tuned / test run")
    a = ap.parse_args()
    model = json.loads(Path(a.model).read_text()) if a.model else {}
    eng = dict(model.get("engine", {}))
    for key, v in (("rsafe", a.rsafe), ("cutoff", a.cutoff), ("nphi", a.nphi), ("ntheta", a.ntheta),
                   ("latexp", a.latexp), ("depexp", a.depexp)):
        if v is not None:
            eng[key] = v
    spectrum = a.spectrum if a.spectrum is not None else model.get("spectrum")
    tuned = bool(eng) or spectrum is not None or a.tag is not None
    engine = ENGINE_TUNED if tuned else ENGINE
    env = dict(os.environ)
    env.update({f"CCC_{kk.upper()}": str(v) for kk, v in eng.items()})
    if not engine.exists():
        sys.exit(f"{engine} missing: build it (see the Dec 8 comparison TPS README)")
    out = ROOT / "data" / "opentps" / a.patient
    inp = out / "inputs.npz"
    if a.calibration == "portpy":
        out = out / "portpy_density"
        out.mkdir(exist_ok=True)
    if a.tag:
        out = out / a.tag
        out.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(inp))
    full = tuple(int(v) for v in d["full_shape_zyx"])
    lo = d["crop_lo_zyx"].astype(np.int64)
    sel = d["ct_voxels"].astype(np.int64)
    ct = density_ct(d, a.calibration)
    nx, ny, nz = ct.imageArray.shape
    # crop F-order (x, y, z) index -> row of the comparison voxels (-1 if not compared)
    kz, jy, ix = np.unravel_index(sel, full)
    ok = (kz >= lo[0]) & (kz < lo[0] + nz) & (jy >= lo[1]) & (jy < lo[1] + ny) & (ix >= lo[2]) & (ix < lo[2] + nx)
    if not ok.all():
        raise RuntimeError("comparison voxels outside the CT crop")
    row_of = np.full(nx * ny * nz, -1, np.int64)
    row_of[(ix - lo[2]) + nx * ((jy - lo[1]) + ny * (kz - lo[0]))] = np.arange(len(sel))

    iso = np.asarray(d["isocenter_mm"][0], float)
    if np.abs(d["isocenter_mm"] - iso).max() > 1e-3:
        raise RuntimeError("beams have different isocentres; one CT per isocentre is not implemented")
    tab = d["portpy_beamlets"]
    work = Path(tempfile.mkdtemp(prefix="ccc_", dir=out))
    (work / "Geometry").mkdir()
    IO.writeCT(ct, str(work / "Geometry"), iso)                 # CT.bin + header, origin relative to iso (cm)
    with open(work / "geometryFilePath.txt", "w") as f:
        f.write("geometry_header\n" + str(work / "Geometry" / "CT_HeaderFile.txt") + "\n")
        f.write("geometry_density\n" + str(work / "Geometry" / "CT.bin") + "\n")
    write_kernel_paths(work / "kernelPaths.txt", spectrum)
    header = IO.read_header(str(work / "Geometry" / "CT_HeaderFile.txt"))

    beams = [g for g in d["gantry_deg"] if a.beams is None or any(abs(g - b) < 0.5 for b in a.beams)]
    for g in beams:
        done_npz = out / (("alignment_" if a.alignment else "") + f"A_ccc_G{g:.0f}.npz")
        if not a.open_only and done_npz.exists() and done_npz.with_suffix(".json").exists():
            print(f"gantry {g:.0f}: already computed ({done_npz.name}), skipped", flush=True)   # resume after a restart
            continue
        bi = int(np.flatnonzero(np.abs(d["gantry_deg"] - g) < 0.5)[0])
        rows = np.flatnonzero(np.abs(tab[:, 1] - g) < 0.5)
        rows = rows[np.argsort(tab[rows, 2])]
        w_mm, h_mm = float(tab[rows[0], 5]), float(tab[rows[0], 6])
        if a.alignment:                                         # symmetric lattice, one beamlet wider
            xm = np.abs(tab[rows, 3]).max() + w_mm
            ym = np.abs(tab[rows, 4]).max() + h_mm
            xs = np.arange(-xm, xm + 1e-6, w_mm)
            ys = np.arange(-ym, ym + 1e-6, h_mm)
            X, Y = np.meshgrid(xs, ys)
            pos = np.column_stack([X.ravel(), Y.ravel()])
        else:
            pos = tab[rows][:, [3, 4]] * np.asarray(a.flip, float)
        nb = len(pos)
        # CCCdoseEngineIO.writeCT swaps x and y, a mirror image of the patient frame, so the engine turns the
        # gantry the other way: its 150 deg beam lands where PortPy's 210 deg is (open fields, RMS 5.6-7.9 %
        # paired this way, 43-50 % otherwise). Gantry 180 is the same either way. Hence 360 - gantry.
        g_engine = (360.0 - float(g)) % 360.0
        i, j, k = IO.getRotatedVersors(g_engine, float(d["couch_deg"][bi]), float(d["collimator_deg"][bi]))
        jobs = min(a.jobs, nb)
        parts = np.array_split(np.arange(nb), jobs)
        procs = []
        t0 = time.perf_counter()
        for p, part in enumerate(parts):
            spec = work / f"beam{g:.0f}_batch{p}.txt"
            with open(spec, "w") as f:
                f.write(f"beamnum:\n{len(part)}\n \n")
                for n_ in part:
                    IO.writeBeamletInFile(f, int(n_), SAD_CM, pos[n_, 0] / 10, pos[n_, 1] / 10, w_mm / 10, h_mm / 10, i, j, k)
            log = open(work / f"beam{g:.0f}_batch{p}.log", "w")
            procs.append((subprocess.Popen([str(engine), str(work / "kernelPaths.txt"), str(work / "geometryFilePath.txt"),
                                            str(spec), str(work / f"beam{g:.0f}_batch{p}.bin")],
                                           cwd=work, stdout=log, stderr=subprocess.STDOUT, env=env), log))
        for pr, log in procs:
            pr.wait()
            log.close()
            # the engine's main returns SUCCESS = 1, but its fatal-error exit (util.cpp nrerror) is also exit(1)
            if pr.returncode != 1 or "run-time error" in Path(log.name).read_text():
                raise RuntimeError(f"CCC engine failed (exit {pr.returncode}); see {log.name}")
        R, C, V = [], [], []
        col = 0
        opn = np.zeros(len(sel), np.float64) if a.open_only else None
        nnz_open = 0
        for p, part in enumerate(parts):
            idx, val = read_batch(work / f"beam{g:.0f}_batch{p}.bin", header)
            if len(idx) != len(part):
                raise RuntimeError(f"batch {p}: {len(idx)} beamlets back for {len(part)}")
            for ii, vv in zip(idx, val):
                r = row_of[ii]
                m = r >= 0
                if opn is not None:
                    np.add.at(opn, r[m], vv[m])
                    nnz_open += int(m.sum())
                    col += 1
                    continue
                R.append(r[m])
                V.append(vv[m])
                C.append(np.full(int(m.sum()), col, np.int64))
                col += 1
            (work / f"beam{g:.0f}_batch{p}.bin").unlink()
        meta = {"gantry": float(g), "gantry_given_to_engine": g_engine, "n_beamlets": nb, "beamlet_mm": [w_mm, h_mm],
                "flip": a.flip, "alignment_lattice": bool(a.alignment), "positions_mm": pos.tolist(),
                "seconds": round(time.perf_counter() - t0), "sad_cm": SAD_CM, "calibration": CALIBRATION[a.calibration],
                "kernels": str(KERNELS), "engine": str(engine), "engine_settings": eng,
                "spectrum": None if spectrum is None else [float(v) for v in spectrum]}
        if opn is not None:
            meta["nnz"] = nnz_open
            np.save(out / f"O_ccc_G{g:.0f}.npy", opn.astype(np.float32))
            (out / f"O_ccc_G{g:.0f}.json").write_text(json.dumps(meta))
            print(f"gantry {g:.0f}: open field, {nb} beamlets, {meta['seconds']} s -> {out}", flush=True)
            continue
        A = sp.csc_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(len(sel), nb), dtype=np.float32)
        name = ("alignment_" if a.alignment else "") + f"A_ccc_G{g:.0f}.npz"
        sp.save_npz(out / name, A)
        meta["nnz"] = int(A.nnz)
        (out / name.replace(".npz", ".json")).write_text(json.dumps(meta))
        print(f"gantry {g:.0f}: {nb} beamlets, {A.nnz / 1e6:.1f} M nonzeros on the comparison voxels, "
              f"{meta['seconds']} s -> {out / name}", flush=True)
    if a.tag or tuned:
        (out / "model.json").write_text(json.dumps({"engine": eng, "spectrum": None if spectrum is None else
                                                    [float(v) for v in spectrum], "calibration": a.calibration}, indent=1))
    for f in work.glob("*"):
        if f.is_file():
            f.unlink()
    for f in (work / "Geometry").glob("*"):
        f.unlink()
    (work / "Geometry").rmdir()
    work.rmdir()


if __name__ == "__main__":
    main()
