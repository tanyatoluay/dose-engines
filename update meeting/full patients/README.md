# Full patients: every engine vs PortPy (Eclipse AAA)

PortPy (the Eclipse AAA influence matrix) is the reference. Three engines are compared against it:

- matRad (pyRadPlan, SVD pencil beam)
- OpenTPS (collapsed cone, with Lung_Patient_51's tuned beam model)
- matRad MC (pyRadMC Monte Carlo)

Every patient is run the same way:

- **Plan:** Dec 8's plan workflow, with PortPy's beamlets and the same weights.
- **CT voxels:** all doses are compared on the DICOM CT voxels. PortPy is upsampled to them; the other engines compute directly on them.
- **Calibration:** one global factor per engine, from a least-squares fit on the open fields above 20 % of PortPy's maximum, with the same-support rule.

Research use only.

## Run it (all on the Mac)

One-time install. pyRadMC goes into the project venv, pinned to the commit used here (stochastic Dij truncation branch); Warp runs on the CPU:

    cd ~/Desktop/rt_agent
    .venv/bin/pip install "pyRadMC[warp] @ git+https://github.com/e0404/pyRadMC.git@acdd432"
    .venv/bin/python -c "import pyradmc, warp; warp.init(); print('pyRadMC ok')"

Then run every patient, every step:

    caffeinate -i .venv/bin/python scripts/full_patients_mac.py --new 5

### Steps per patient

The script runs these steps for each patient. It skips any step whose output already exists, so a rerun resumes where it stopped.

1. Download from PortPy.
2. Build the DICOM.
3. PortPy and matRad open fields on the CT voxels.
4. The plan on the CT voxels.
5. OpenTPS inputs.
6. OpenTPS dose.
7. OpenTPS comparison.
8. matRad MC (`scripts/mc_portpy_plan.py`). This uses `~/rt_agent_work/code/rt_agent/dicom/mc_engine.py` and takes about 40 min.
9. The comparison (`engines_vs_portpy.py`), written into `<patient>/` in this folder.

At the end, `summary_all_patients.py` writes the workbook across all patients:

- `Full_patients_PortPy_vs_all_engines.xlsx`
- `figures/`

Progress is in `results/ct_grid/full_patients_status.json` and `results/ct_grid/<patient>/full_patients_log.txt`.

### Patients

- **Order:** Lung_Patient_51 (already done), 101, then the next 5 PortPy lung patients (2, 4, 5, 6, 7), with Lung_Patient_3 last.
- **Why patient 3 is last:** it has 3.8 M CT voxels to compare, more than twice patient 51's 1.7 M, and it ran out of memory during step 3.

## One patient by hand

    .venv/bin/python scripts/mc_portpy_plan.py --patient Lung_Patient_101
    .venv/bin/python "update meeting/full patients/engines_vs_portpy.py" --patient Lung_Patient_101
    .venv/bin/python "update meeting/full patients/summary_all_patients.py"
