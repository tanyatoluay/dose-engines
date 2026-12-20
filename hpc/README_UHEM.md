# Running the patient pipeline on UHEM

Same code, same settings, same CT grid as the Mac. Each patient runs as one SLURM job on its own node,
all patients in parallel. The OpenTPS CCC step uses every core of the node (CCC_JOBS).

**All 15 patients run on UHEM** (51, 101, 3, 2, 4, 5, 6, 7 and the next 7 lung patients on Hugging Face;
hpc/2_download.py picks them), so the whole set comes from one machine. The Mac's results for 51, 101, 3 (and 2)
are the check that UHEM reproduces them. pull_from_uhem.sh moves the Mac's own results to mac_results_backup_<date>/
before copying UHEM's in, so nothing is lost.

## Steps

| # | Where | Command |
|---|---|---|
| 1 | Mac | `bash hpc/push_to_uhem.sh <user>@<uhem-login-host> <project-dir-on-uhem>`: copies the code (no envs, no data) |
| 2 | UHEM login node | `cd <project-dir-on-uhem> && bash hpc/0_probe.sh > probe.txt 2>&1`: send probe.txt to Claude (light: only reads) |
| 3+4 | UHEM login node | `mkdir -p hpc/logs && sbatch hpc/setup_job.slurm`: a SLURM job (never run heavy work on the login node: UHEM stops it) that builds both Python envs, compiles the CCC engines and downloads the 15 patients (~3 GB each). Log: hpc/logs/setup_<jobid>.out |
| 5 | UHEM login node | edit partition / account / cores / time at the top of `hpc/run_patient.slurm` |
| 6 | UHEM login node | **Check first:** `bash hpc/3_submit.sh` with only Lung_Patient_51 in hpc/patients.txt (see below) |
| 7 | UHEM login node | put the real list back (`.venv/bin/python hpc/2_download.py --n 15 --list-only`), then `bash hpc/3_submit.sh` |
| 8 | Mac | `bash hpc/pull_from_uhem.sh <user>@<host> <dir> Lung_Patient_5 ...`: results + Excel back, summary rebuilt |

## Consistency check before the real run (step 6)

Different machine and compiler (g++ on Linux, clang++ on the Mac) can shift numbers slightly. Run one finished
patient on UHEM and compare with the Mac:

    .venv/bin/python -c "import sys; sys.path.insert(0,'scripts'); import full_patients_mac as F; F.download('Lung_Patient_51')"
    echo Lung_Patient_51 > hpc/patients.txt && bash hpc/3_submit.sh

Then compare `update meeting/full patients/Lung_Patient_51/Dec15_Lung_Patient_51_all_engines_summary.json`
with the Mac's (Claude can do this). pyRadPlan and OpenTPS should agree to rounding; Monte Carlo within its noise.

## Watching and resuming

- `squeue -u $USER`; job output in `hpc/logs/`; per patient `results/ct_grid/<P>/full_patients_log.txt` and
  `results/ct_grid/<P>/uhem_status.json`.
- A job that hits its time limit or fails: just `bash hpc/3_submit.sh` again. Finished steps and finished CCC
  beams are skipped.
- Put the project on the cluster's scratch/work file system, not $HOME: each patient needs ~10 GB.
