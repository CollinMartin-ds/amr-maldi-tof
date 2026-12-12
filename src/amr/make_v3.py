"""Build dataset v3 from the v2 exports: hospital-hygiene samples removed, splits grouped by patient.

Why (baseline audit, 11 Dec 2026):
- DRIAMS-A hospital-hygiene samples are screening swabs grown on selective media; 98-99% are resistant and they are
  about half of all resistant spectra. The medium is visible in the spectrum (hygiene vs not: AUROC 0.93-0.98), so
  models learned a shortcut. Weis et al. (2022) exclude these samples; without them our scores match the paper.
- Several hospital stays (cases) can belong to one patient. v3 groups every split by patient_no instead of case_no.
  Note: DRIAMS patient IDs carry the year, so a patient can only be linked within one year.
- The v2 locked test set had 112-149 spectra per pair from patients also in the dev set, and its 2018 part was used
  for the clean temporal RQ (c) test. v3 draws a new locked test set (20%, grouped by patient, seed 42).

Needs data/raw/<year>_strat.csv (DRIAMS-A id files) and data/processed/DRIAMS-A/<pair>.npz (v2 export).
Writes data/processed/DRIAMS-A_v3/<pair>.npz and data/splits/DRIAMS-A_v3/<pair>_split.csv.
Usage (repo root):  PYTHONPATH=src python -m amr.make_v3
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
SPLIT_SEED = 42


def load_strat():
    rows = []
    for year in ["2015", "2016", "2017", "2018"]:
        d = pd.read_csv(ROOT / "data/raw" / f"{year}_strat.csv", dtype=str, keep_default_na=False, low_memory=False)
        d["year"] = year
        rows.append(d[["code", "year", "workstation", "patient_no", "case_no"]])
    st = pd.concat(rows).drop_duplicates(["year", "code"])
    return st


def main():
    st = load_strat()
    out_x, out_s = ROOT / "data/processed/DRIAMS-A_v3", ROOT / "data/splits/DRIAMS-A_v3"
    out_x.mkdir(parents=True, exist_ok=True)
    out_s.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        z = np.load(ROOT / "data/processed/DRIAMS-A" / f"{pair}.npz", allow_pickle=False)
        m = pd.DataFrame({"year": z["year"].astype(str), "code": z["code"].astype(str), "y": z["y"].astype(int)})
        m = m.merge(st, on=["year", "code"], how="left", validate="one_to_one")
        assert m.patient_no.notna().all(), f"{pair}: spectra missing from the strat files"
        keep = (m.workstation != "HospitalHygiene").to_numpy()
        m, X = m[keep].reset_index(drop=True), z["X"][keep]
        test_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=SPLIT_SEED)
                        .split(np.zeros(len(m)), m.y, m.patient_no))[1]
        m["fold"] = "dev"
        m.loc[test_idx, "fold"] = "test"
        assert not set(m.patient_no[m.fold == "dev"]) & set(m.patient_no[m.fold == "test"])
        np.savez_compressed(out_x / f"{pair}.npz", X=X, year=m.year.to_numpy(str), code=m.code.to_numpy(str),
                            group=m.patient_no.to_numpy(str), case=m.case_no.to_numpy(str),
                            workstation=m.workstation.to_numpy(str), y=m.y.to_numpy(int), fold=m.fold.to_numpy(str))
        m.rename(columns={"patient_no": "group", "case_no": "case"})[
            ["year", "code", "group", "case", "workstation", "y", "fold"]].to_csv(out_s / f"{pair}_split.csv", index=False)
        print(f"{pair}: kept {len(m)} of {keep.size} spectra (removed {(~keep).sum()} hygiene); "
              f"resistant {m.y.mean():.1%}; dev {np.sum(m.fold == 'dev')} / test {np.sum(m.fold == 'test')} "
              f"({m.y[m.fold == 'dev'].mean():.1%} / {m.y[m.fold == 'test'].mean():.1%} resistant); "
              f"patients {m.patient_no.nunique()}")


if __name__ == "__main__":
    main()
