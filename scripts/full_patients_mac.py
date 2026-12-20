"""Full patients (Dec 15): every Mac-side step for every patient, on the CT voxels, Dec 8's settings.

    cd ~/Desktop/rt_agent
    caffeinate -i .venv/bin/python scripts/full_patients_mac.py --new 5

Patients: Lung_Patient_51 and 101 (already downloaded), the first --new PortPy lung patients
on Hugging Face (PortPy-Project/PortPy_Dataset, planner beams only) that are not on this Mac yet,
in numerical order, and Lung_Patient_3 last (largest). Per patient, each step is skipped when its output exists (rerun = resume):

  1 download      PortPy data (CT, structures, planner beams with inf_matrix_full) -> data/data/<P>
  2 dicom         scripts/make_test_dicom.py                  -> data/dicom/<P> (CT, RTSTRUCT, RTPLAN)
  3 open fields   scripts/compare_dose_matrices.py --portpy-lattice   -> results/ct_grid/<P>/open_fields_lattice
  4 plan          scripts/ct_grid_plan.py --portpy-lattice            -> results/ct_grid/<P>/plan_lattice
                  (PortPy on the CT voxels + matRad/pyRadPlan on the CT voxels, same beamlets)
  5 OpenTPS in    scripts/opentps_prepare.py                  -> data/opentps/<P>/inputs.npz
  6 OpenTPS CCC   scripts/opentps_ccc_dose.py with Lung_Patient_51's tuned beam model (Dec 8, unchanged)
                                                              -> data/opentps/<P>/portpy_density/tuned
  7 OpenTPS cmp   scripts/opentps_compare.py --calibration tuned      -> results/ct_grid/<P>/opentps_tuned
  8 matRad MC     scripts/mc_portpy_plan.py (pyRadMC, Warp on the CPU; needs pyRadMC in .venv, see
                  "update meeting/full patients/README.md")           -> results/ct_grid/<P>/plan_mc
  9 compare       "update meeting/full patients/engines_vs_portpy.py": every engine vs PortPy, one calibration
                  rule, same CT voxels                                -> "update meeting/full patients/<P>/"
At the end: summary_all_patients.py -> "update meeting/full patients/Full_patients_PortPy_vs_all_engines.xlsx". Progress: results/ct_grid/full_patients_status.json and a log per
patient (results/ct_grid/<P>/full_patients_log.txt). A failing step is logged and the next patient
starts. Research use only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "PortPy-Project/PortPy_Dataset"
DONE = ["Lung_Patient_51", "Lung_Patient_101"]
LAST = ["Lung_Patient_3"]          # largest patient (3.8 M CT voxels, ran out of memory first): run it last
PY = str(ROOT / ".venv" / "bin" / "python")
OTPS = str(ROOT / "external" / "otps-venv" / "bin" / "python")
MODEL = ROOT / "results" / "ct_grid" / "Lung_Patient_51" / "opentps_tuning" / "model_tuned.json"
STATUS = ROOT / "results" / "ct_grid" / "full_patients_status.json"
if os.environ.get("STATUS_FILE"):            # parallel HPC jobs: one status file per job (hpc/run_patient.slurm)
    STATUS = ROOT / os.environ["STATUS_FILE"]
FP = ROOT / "update meeting" / "full patients"


def new_patients(n: int) -> list[str]:
    """First n Lung patients on Hugging Face that have planner beams and are not here yet."""
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    have = {f.split("/")[1] for f in files if re.fullmatch(r"data/Lung_Patient_\d+/PlannerBeams\.json", f)}
    local = {p.name for p in (ROOT / "data" / "data").iterdir() if (p / "PlannerBeams.json").exists()}
    cand = sorted(have - local - set(DONE) - set(LAST), key=lambda p: int(p.rsplit("_", 1)[1]))
    return cand[:n]


def download(p: str):
    import portpy.photon as pp
    tmp = ROOT / "data" / "_hf_download"
    tmp.mkdir(parents=True, exist_ok=True)
    de = pp.DataExplorer(hf_repo_id=REPO, local_download_dir=str(tmp), patient_id=p)   # PortPy reads self.patient_id; unset otherwise
    de.filter_and_download_hf_dataset(patient_ids=[p], use_planner_beams_only=True)
    src = tmp / "data" / p
    if not (src / "PlannerBeams.json").exists():
        raise RuntimeError(f"download of {p} incomplete: {src}")
    shutil.move(str(src), str(ROOT / "data" / "data" / p))


def steps(p: str):
    res, dat = ROOT / "results" / "ct_grid" / p, ROOT / "data"
    return [
        ("download", dat / "data" / p / "PlannerBeams.json", lambda: download(p)),
        ("dicom", dat / "dicom" / p / "RP.dcm",
         [PY, "scripts/make_test_dicom.py", "--patient", p, "--out", f"data/dicom/{p}"]),
        ("open_fields", res / "open_fields_lattice" / "comparison_ct_grid.json",
         [PY, "scripts/compare_dose_matrices.py", "--patient", p, "--portpy-lattice"]),
        ("plan", res / "plan_lattice" / "per_beam.npz",
         [PY, "scripts/ct_grid_plan.py", "--patient", p, "--portpy-lattice"]),
        ("opentps_inputs", dat / "opentps" / p / "inputs.npz",
         [PY, "scripts/opentps_prepare.py", "--patient", p]),
        ("opentps_ccc", dat / "opentps" / p / "portpy_density" / "tuned" / "model.json",
         [OTPS, "scripts/opentps_ccc_dose.py", "--patient", p, "--model", str(MODEL), "--tag", "tuned",
          "--jobs", os.environ.get("CCC_JOBS", "7")]),   # CCC_JOBS: engine processes (cores); 7 on the Mac
        ("opentps_compare", res / "opentps_tuned" / "plan_doses.npz",
         [PY, "scripts/opentps_compare.py", "--patient", p, "--calibration", "tuned"]),
        ("matrad_mc", res / "plan_mc" / "meta.json",
         [PY, "scripts/mc_portpy_plan.py", "--patient", p, "--root", str(ROOT)]),
        ("compare", FP / p / f"Dec15_{p}_all_engines_summary.json",
         [PY, str(FP / "engines_vs_portpy.py"), "--patient", p, "--root", str(ROOT), "--out", str(FP / p)]),
    ]


def save_status(st):
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(st, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=int, default=5, help="how many new PortPy patients to add")
    ap.add_argument("--patients", nargs="*", default=None, help="explicit list instead (skips the Hugging Face listing)")
    a = ap.parse_args()
    st = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    if a.patients:
        pats = a.patients
    else:
        new = (st.get("new_patients") or new_patients(a.new))[:a.new]
        st["new_patients"] = new
        pats = DONE + new + LAST
    st["patients"] = pats
    print("patients:", ", ".join(pats), flush=True)
    for p in pats:
        res = ROOT / "results" / "ct_grid" / p
        res.mkdir(parents=True, exist_ok=True)
        ps = st.setdefault(p, {})
        with open(res / "full_patients_log.txt", "a") as log:
            for name, out, cmd in steps(p):
                if out.exists():
                    ps[name] = ps.get(name) if str(ps.get(name, "")).startswith("done") else "done (existing)"
                    continue
                t = time.perf_counter()
                ps[name] = f"running since {time.strftime('%Y-%m-%d %H:%M')}"
                save_status(st)
                print(f"{p}: {name} ...", flush=True)
                log.write(f"\n===== {name} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                log.flush()
                try:
                    if callable(cmd):
                        cmd()
                    else:
                        r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                        if r.returncode:
                            raise RuntimeError(f"exit code {r.returncode}")
                    if not out.exists():
                        raise RuntimeError(f"finished without {out}")
                    ps[name] = f"done in {time.perf_counter() - t:.0f} s"
                except Exception as e:       # log it and move on to the next patient
                    ps[name] = f"FAILED: {e}"
                    log.write(f"FAILED: {e}\n")
                    print(f"{p}: {name} FAILED ({e}); see {res / 'full_patients_log.txt'}", flush=True)
                    save_status(st)
                    break
                save_status(st)
                print(f"{p}: {name} {ps[name]}", flush=True)
    save_status(st)
    if os.environ.get("SKIP_SUMMARY"):          # parallel HPC jobs: the summary is rebuilt once, at the end
        print("summary workbook skipped (SKIP_SUMMARY)", flush=True)
    else:
        r = subprocess.run([PY, str(FP / "summary_all_patients.py"), "--dir", str(FP)], cwd=ROOT)
        print("summary workbook", "written" if r.returncode == 0 else "FAILED", flush=True)
    print("all patients done; status in", STATUS, flush=True)


if __name__ == "__main__":
    sys.exit(main())
