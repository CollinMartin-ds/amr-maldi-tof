"""Run RQ (d), the uncertainty pipeline, on DRIAMS v3 data with the old v2 tuned hyperparameters.

    caffeinate -i python3 run_uncertainty.py            # full run, ~1.5-2.5 h
    caffeinate -i python3 run_uncertainty.py --smoke    # 1-minute check on synthetic data

Extra arguments are passed to amr.uncertainty (e.g. --pairs S_aureus_oxacillin, --settings within_A).
Resumable: run it again after an interruption and finished units are skipped.
Output: results/v3/uncertainty/
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["AMR_VERSION"] = "v3"          # must be set before amr.config is imported
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
PARAMS = ROOT / "results/weis2022_v2/DRIAMS-A/frozen_params.csv"
OUT = ROOT / "results/v3/uncertainty"


def check():
    import sklearn
    problems = []
    if sklearn.__version__ != "1.7.2":
        problems.append(f"scikit-learn is {sklearn.__version__}, need 1.7.2: pip install scikit-learn==1.7.2")
    needed = [PARAMS]
    needed += [ROOT / "data/processed/DRIAMS-A_v3" / f"{p}.npz" for p in PAIRS]
    needed += [ROOT / "data" / f"{p}_{s}.npz" for p in PAIRS for s in ("cross_site", "combined")]
    problems += [f"missing {f.relative_to(ROOT)}" for f in needed if not f.exists()]
    if problems:
        sys.exit("cannot start:\n  " + "\n  ".join(problems))
    print(f"scikit-learn {sklearn.__version__}, all input files present")


if __name__ == "__main__":
    extra = sys.argv[1:]
    if "--smoke" not in extra:
        check()
        (OUT / "long").mkdir(parents=True, exist_ok=True)
        (OUT / "preds").mkdir(parents=True, exist_ok=True)
    from amr import uncertainty
    sys.argv = ["amr.uncertainty", "--params", str(PARAMS), *extra]
    uncertainty.main()
