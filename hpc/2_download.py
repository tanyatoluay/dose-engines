"""Run on the UHEM LOGIN node (compute nodes usually have no internet):

    .venv/bin/python hpc/2_download.py --n 15

Picks the patients for UHEM and downloads their PortPy data, so the jobs never need the internet.
All patients run on UHEM, so the whole set is computed on one machine: first the 8 already started on
the Mac (51, 101, 3, 2, 4, 5, 6, 7; 51, 101 and 3 double as a check against the Mac's results), then the next
lung patients on Hugging Face that have planner beams, in numerical order, until --n patients.
Writes hpc/patients.txt (one per line), which 3_submit.sh reads.
Already-downloaded patients are skipped, so re-running is safe.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import full_patients_mac as F  # noqa: E402  (same download code as the Mac run)

FIRST = ["Lung_Patient_51", "Lung_Patient_101", "Lung_Patient_3", "Lung_Patient_2", "Lung_Patient_4",
         "Lung_Patient_5", "Lung_Patient_6", "Lung_Patient_7"]

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=15, help="how many patients UHEM should run")
ap.add_argument("--list-only", action="store_true", help="only write hpc/patients.txt, no download")
ap.add_argument("--allow-reduced-beams", action="store_true",
                help="accept patients for which PortPy provides only some planner beams (they use those beams)")
a = ap.parse_args()

from huggingface_hub import HfApi  # noqa: E402
files = HfApi().list_repo_files(F.REPO, repo_type="dataset")
have = sorted({f.split("/")[1] for f in files if re.fullmatch(r"data/Lung_Patient_\d+/PlannerBeams\.json", f)},
              key=lambda p: int(p.rsplit("_", 1)[1]))
fileset = set(files)


def complete(p):
    """True if PortPy will download every planner beam listed in the patient's PlannerBeams.json.
    PortPy drops beams whose files are missing and also DUPLICATE beams (same gantry, collimator, couch, energy
    and isocentre: PortPy's filter_beams fingerprint). Patients with either (e.g. Lung_Patient_11-14) would get
    fewer beams than PlannerBeams.json lists and break make_test_dicom.py, so they are skipped."""
    import json
    from huggingface_hub import hf_hub_download
    get = lambda f: json.loads(Path(hf_hub_download(F.REPO, f"data/{p}/{f}", repo_type="dataset")).read_text())
    ids = get("PlannerBeams.json")["IDs"]
    missing = [i for i in ids if f"data/{p}/Beams/Beam_{i}_MetaData.json" not in fileset
               or f"data/{p}/Beams/Beam_{i}_Data.h5" not in fileset]
    if missing:
        print(f"{p}: skipped, planner beams {missing} are not in the dataset", flush=True)
        return False
    seen, dup = {}, []
    for i in ids:
        b = get(f"Beams/Beam_{i}_MetaData.json")
        iso = b.get("iso_center", {})
        fp = (b.get("gantry_angle"), b.get("collimator_angle"), b.get("couch_angle"), b.get("energy_MV"),
              round(iso.get("x_mm", 0), 2), round(iso.get("y_mm", 0), 2), round(iso.get("z_mm", 0), 2))
        if fp in seen:
            dup.append((seen[fp], i))
        seen.setdefault(fp, i)
    if dup:
        print(f"{p}: skipped, duplicate planner beams {dup} (PortPy keeps one of each)", flush=True)
        return False
    return True


KNOWN_BAD = set()   # 11-14 only lost beams to rate-limited downloads; missing beams are now fetched directly


def downloaded_complete(p):
    """After download: does the patient folder hold every beam its PlannerBeams.json lists? This is exactly what
    make_test_dicom.py needs, whatever rule made PortPy leave a beam out."""
    import json
    d = ROOT / "data" / "data" / p
    ids = json.loads((d / "PlannerBeams.json").read_text())["IDs"]
    missing = [i for i in ids if not (d / "Beams" / f"Beam_{i}_MetaData.json").exists()
               or not (d / "Beams" / f"Beam_{i}_Data.h5").exists()]
    if missing:
        # The files exist on Hugging Face; PortPy skips beams whose metadata request failed (unauthenticated
        # requests are rate limited). Fetch the missing beams directly, with retries and growing pauses.
        import time
        from huggingface_hub import hf_hub_download
        tmp = ROOT / "data" / "_hf_beamfix"
        (d / "Beams").mkdir(exist_ok=True)
        for i in missing:
            for name in (f"Beam_{i}_MetaData.json", f"Beam_{i}_Data.h5"):
                if (d / "Beams" / name).exists():
                    continue
                for attempt in range(6):
                    try:
                        src = hf_hub_download(F.REPO, f"data/{p}/Beams/{name}", repo_type="dataset", local_dir=str(tmp))
                        shutil.copy2(src, d / "Beams" / name)
                        print(f"{p}: fetched {name} directly", flush=True)
                        break
                    except Exception as e:  # rate limit or network: wait and retry
                        wait = 30 * (attempt + 1)
                        print(f"{p}: {name} attempt {attempt + 1} failed ({e.__class__.__name__}); retrying in {wait} s",
                              flush=True)
                        time.sleep(wait)
        shutil.rmtree(tmp, ignore_errors=True)
        missing = [i for i in ids if not (d / "Beams" / f"Beam_{i}_MetaData.json").exists()
                   or not (d / "Beams" / f"Beam_{i}_Data.h5").exists()]
    if missing and a.allow_reduced_beams:
        # Use the beams PortPy provides: PlannerBeams.json is rewritten to them (original kept next to it) and
        # the patient is listed in hpc/reduced_beams.txt, so every engine and PortPy see the same, smaller beam set.
        have_ids = [i for i in ids if i not in missing]
        orig = d / "PlannerBeams_original.json"
        if not orig.exists():
            shutil.copy2(d / "PlannerBeams.json", orig)
        (d / "PlannerBeams.json").write_text(json.dumps({"IDs": have_ids}, indent=2))
        with open(ROOT / "hpc" / "reduced_beams.txt", "a") as f:
            f.write(f"{p}: planner beams {ids}, used {have_ids} (PortPy did not provide {missing})\n")
        print(f"{p}: REDUCED beams, using {have_ids} of planner beams {ids}", flush=True)
        return True
    if missing:
        print(f"{p}: skipped, PortPy did not download planner beams {missing}", flush=True)
    return not missing


import shutil  # noqa: E402
(ROOT / "data" / "data").mkdir(parents=True, exist_ok=True)
pats = [p for p in FIRST if p in have]
for p in have:
    if len(pats) >= a.n:
        break
    if p in pats or (p in KNOWN_BAD and not a.allow_reduced_beams) or not complete(p):
        continue
    if a.list_only:
        pats.append(p); continue
    if not (ROOT / "data" / "data" / p / "PlannerBeams.json").exists():
        print(p, "downloading ...", flush=True)
        F.download(p)
    if downloaded_complete(p):
        pats.append(p)
        print(p, "ok", flush=True)
    else:
        shutil.rmtree(ROOT / "data" / "data" / p, ignore_errors=True)   # free the space, try the next patient
pats = pats[:a.n]
(ROOT / "hpc" / "patients.txt").write_text("\n".join(pats) + "\n")
print("UHEM patients:", ", ".join(pats))
