"""Plan every PortPy dataset patient from its DICOM, streamed from Hugging Face.

    python scripts/batch_portpy_dicom.py --site Lung --method rule --out results/batch_lung

For each patient that has CT + RTSTRUCT + the ECHO IMRT RTPLAN/RTDOSE:
  1. download only data/<patient>/DicomFiles (~90 MB; PortPy's precomputed influence
     matrices, ~100 GB per patient, are never downloaded)
  2. compute the dose influence matrix with pyRadPlan
  3. validate it: rebuild the ECHO plan's fluence from its MLC sequences, compute
     dose = A x and compare with Eclipse's RTDOSE (gamma, per-tissue ratio, DVH metrics)
  4. tune the plan (--method) and score it next to the ECHO plan's RTDOSE
  5. keep the per-patient summary, figures and validation; delete DICOM and matrix
     (--keep to keep them)

Resumable: patients with a finished row.json are skipped. Results: <out>/<patient>/ and
<out>/results.csv. Research use only.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPO = "PortPy-Project/PortPy_Dataset"


def list_patients(site: str) -> list[str]:
    """Patients of a site whose DicomFiles hold an RTSTRUCT and the ECHO IMRT plan + dose."""
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    have: dict[str, set] = {}
    for f in files:
        parts = f.split("/")
        if len(parts) == 4 and parts[0] == "data" and parts[2] == "DicomFiles" \
                and parts[1].startswith(f"{site}_Patient_"):
            n = parts[3]
            kind = "RS" if n.startswith("RS") else n
            have.setdefault(parts[1], set()).add(kind)
    need = {"RS", "rt_plan_echo_imrt.dcm", "rt_dose_echo_imrt.dcm"}
    return sorted((p for p, k in have.items() if need <= k), key=lambda p: int(p.rsplit("_", 1)[1]))


def fetch(pid: str, dest: Path) -> Path:
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"data/{pid}/DicomFiles/*"],
                      local_dir=str(dest), max_workers=8)
    return dest / "data" / pid / "DicomFiles"


def run_patient(pid: str, args, cfg: dict, out: Path) -> dict:
    from rt_agent.backends.dicom_backend import DicomBackend
    from rt_agent.baselines import BASELINES
    from rt_agent.config import build_env
    from rt_agent.dicom.validate import validate_h5
    from rt_agent.visualize import plot_dose_views, save_plan_figures

    row: dict = {"patient": pid}
    work = Path(tempfile.mkdtemp(prefix=f"{pid}_", dir=args.work_dir))
    try:
        t = time.perf_counter()
        ddir = fetch(pid, work)
        row["download_s"] = round(time.perf_counter() - t, 1)
        row["dicom_mb"] = round(sum(f.stat().st_size for f in ddir.iterdir()) / 1e6, 1)

        t = time.perf_counter()
        backend = DicomBackend(pid, dicom_dir=str(ddir), cache_dir=str(work / "cache"),
                               **{k: v for k, v in cfg["dicom"].items()
                                  if k not in ("dicom_root", "dicom_dir", "cache_dir")})
        row["dose_matrix_s"] = round(time.perf_counter() - t, 1)
        d = backend.describe()
        row["n_beamlets"] = d["influence_matrix_shape"][1]
        row["prescription"] = d["prescription"]
        row["structures_missing"] = [s for s in ("PTV", "CORD", "ESOPHAGUS", "HEART", "LUNGS_NOT_GTV")
                                     if s not in backend.structure_names()]

        # --- dose engine validation against Eclipse
        t = time.perf_counter()
        v = validate_h5(backend.h5_path, str(next(ddir.glob("rt_plan_echo_imrt.dcm"))))
        v.pop("dose"); v.pop("ref")
        row["validation_s"] = round(time.perf_counter() - t, 1)
        (out / "validation.json").write_text(json.dumps(v, indent=1, default=str))
        row.update({"calib_gy_per_mu": round(v["calibration_gy_per_unit"], 5),
                    "fluence_coverage_min": min(v["beamlet_coverage_of_fluence"]),
                    "gamma_3_3": v["gamma_3pct_3mm"], "gamma_2_2": v["gamma_2pct_2mm"],
                    "ratio_lung": v["dose_ratio_by_tissue"]["lung"],
                    "ratio_soft": v["dose_ratio_by_tissue"]["soft_tissue"],
                    "ratio_bone": v["dose_ratio_by_tissue"]["bone"],
                    "val_ptv_d95_ours": v["ours"].get("PTV", {}).get("D95"),
                    "val_ptv_d95_tps": v["tps"].get("PTV", {}).get("D95")})

        # --- planning
        t = time.perf_counter()
        env = build_env(cfg, backend, out_dir=out)
        rng = np.random.default_rng(cfg.get("seed", 0))
        if args.method in BASELINES:
            BASELINES[args.method](env, rng=rng)
        else:
            raise SystemExit("only fixed/rule/random are supported in batch mode")
        row["planning_s"] = round(time.perf_counter() - t, 1)
        best = env.best_iteration()
        it0 = env.iterations[0]["evaluation"]
        row.update({"score_iter0": round(it0["score"], 2), "passed_iter0": it0["n_passed"],
                    "score_best": round(best["evaluation"]["score"], 2),
                    "passed_best": best["evaluation"]["n_passed"],
                    "n_criteria": best["evaluation"]["n_criteria"],
                    "not_evaluable": getattr(env.scorecard, "not_evaluable", [])})

        ref = backend.reference_result()
        ref_metrics = {}
        for name, kind, struct, param in env._obs_metrics:
            try:
                ref_metrics[name] = backend.metric(ref, kind, struct, param)
            except Exception:
                ref_metrics[name] = float("nan")
        ref_eval = env.scorecard.evaluate(ref_metrics)
        row.update({"score_echo": round(ref_eval["score"], 2), "passed_echo": ref_eval["n_passed"]})
        for c in best["evaluation"]["criteria"]:
            row[f"ours_{c['criterion']}"] = round(c["value"], 2)
        for c in ref_eval["criteria"]:
            row[f"echo_{c['criterion']}"] = round(c["value"], 2)

        result = env._handles[best["iteration"]]
        if not args.no_figures:
            save_plan_figures(backend, result, out, compare=("ECHO plan (Eclipse)", ref))
            plot_dose_views(backend, ref, out / "reference_dose_views.png",
                            title=f"{pid}: ECHO plan dose (Eclipse RTDOSE)")
        (out / "summary.json").write_text(json.dumps(
            {**row, "env": env.summary(), "reference_evaluation": ref_eval, "backend": d},
            indent=1, default=str))
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "error"
        row["error"] = repr(exc)[:500]
        (out / "error.txt").write_text(traceback.format_exc())
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    return row


def _retry(fn, tries=5, wait_s=10):
    """File writes on an iCloud-synced folder (e.g. the Desktop) can time out (errno 60)."""
    for k in range(tries):
        try:
            return fn()
        except (TimeoutError, OSError) as exc:
            if k == tries - 1 or getattr(exc, "errno", None) not in (60, None):
                raise
            time.sleep(wait_s)


def write_csv(rows: list[dict], path: Path) -> None:
    _retry(lambda: _write_csv(rows, path))


def _write_csv(rows: list[dict], path: Path) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="Lung")
    ap.add_argument("--patients", nargs="*", help="subset (default: all usable patients of the site)")
    ap.add_argument("--limit", type=int, default=None, help="first N patients only")
    ap.add_argument("--config", default="config/dicom_lung.json")
    ap.add_argument("--method", default="rule", choices=["fixed", "rule", "random"])
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--out", default="results/batch_lung")
    ap.add_argument("--work-dir", default=None, help="temp space for DICOM + matrix (default: system temp)")
    ap.add_argument("--keep", action="store_true", help="keep downloaded DICOM and matrix")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    from rt_agent.config import load_config
    cfg = load_config(args.config)
    if args.budget is not None:
        cfg["budget"] = args.budget
    out_root = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    patients = args.patients or list_patients(args.site)
    if args.limit:
        patients = patients[:args.limit]
    print(f"{len(patients)} patients: {patients[0]} .. {patients[-1]}", flush=True)

    rows = []
    for i, pid in enumerate(patients, 1):
        out = out_root / pid
        done = out / "row.json"
        if done.exists():
            rows.append(json.loads(_retry(done.read_text)))
            continue
        out.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        row = run_patient(pid, args, cfg, out)
        if row["status"] == "error" and "TimeoutError" in row.get("error", ""):
            print(f"{pid}: file timeout, retrying once", flush=True)
            time.sleep(30)
            row = run_patient(pid, args, cfg, out)
        row["total_s"] = round(time.perf_counter() - t, 1)
        if row["status"] == "ok":
            _retry(lambda: done.write_text(json.dumps(row, indent=1, default=str)))
            (out / "error.txt").unlink(missing_ok=True)
        rows.append(row)
        write_csv(rows, out_root / "results.csv")
        msg = (f"gamma3/3 {row['gamma_3_3']:.3f}  score iter0 {row['score_iter0']:.1f} -> "
               f"{row['score_best']:.1f} ({row['passed_best']}/{row['n_criteria']})  "
               f"ECHO {row['score_echo']:.1f}" if row["status"] == "ok" else row["error"])
        print(f"[{i}/{len(patients)}] {pid}: {msg}  ({row['total_s']:.0f} s)", flush=True)
    write_csv(rows, out_root / "results.csv")


if __name__ == "__main__":
    main()
