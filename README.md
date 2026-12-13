# AMR prediction from MALDI-TOF mass spectra

**ML for Healthcare (UC3M, 2026/27): Project 1, AI in Microbiology**

MALDI-TOF identifies the species of a clinical isolate in minutes. The antimicrobial
susceptibility test (AST) takes another 24–72 h. This project asks whether resistance
can be predicted straight from the spectrum, so that empirical therapy can be adjusted
a day or two earlier.

> **Decision supported:** *Within one hour of species identification, flag isolates
> likely to be resistant to <drug> so that empirical therapy can be adjusted.*

## Core task

Binary resistance prediction (S vs. R; I is merged into R) for the reference
species–drug pairs from Weis et al. (2022):

| Species                 | Drug         |
|-------------------------|--------------|
| *Staphylococcus aureus* | oxacillin (MRSA) |
| *Escherichia coli*      | ceftriaxone  |
| *Klebsiella pneumoniae* | ceftriaxone  |

Baselines to reproduce: logistic regression, LightGBM and MLP on binned spectra.

## Research questions (pick ≥ 2)

- [ ] (a) Representation: binned vs. peak lists vs. learned (1D CNN / transformer / PIKE)
- [ ] (b) One model per pair vs. multi-task / multi-label
- [ ] (c) Generalisation over time (early → late years) and across hospitals (A → B/C/D)
- [ ] (d) Calibration and selective prediction
- [ ] (e) Low-data regimes: learning curves, transfer, semi-supervised

## Data

DRIAMS: Weis et al., Dryad, [doi:10.5061/dryad.bzkh1899q](https://doi.org/10.5061/dryad.bzkh1899q).
Download **DRIAMS-A** only at first. Put it under `data/raw/` (this folder is git-ignored;
never commit data).

```
data/
  raw/        # DRIAMS download (untouched)
  processed/  # binned spectra / peak lists
  splits/     # split files (patient-level, committed to git)
```

**Splits are made at patient/isolate level, never at spectrum level.** The test set is
fixed in week 1 and is not looked at until week 4.

**Data versions.** All scripts read the version set by `AMR_VERSION` (default `v3`, see `src/amr/config.py`).

| Version | DRIAMS-A data | Grouping | Files |
|---|---|---|---|
| `v3` (current) | Hospital-hygiene samples removed, as in Weis et al. (screening swabs on selective media: ~98% resistant and recognisable from the spectrum, see notebook 06, section 5b) | Patient, in every split including the inner tuning folds; new locked test set with no patient in the dev set | `data/processed/DRIAMS-A_v3/`, `data/splits/DRIAMS-A_v3/`, `results/weis2022_v3/`, `results/v3/` |
| `v2` (first) | All workstations | Case (inner tuning folds not grouped) | `data/processed/DRIAMS-A/`, `data/splits/DRIAMS-A/`, `results/weis2022_v2/`, `results/rqC/`, ... |

To build v3 locally, put the DRIAMS-A id files `<year>_strat.csv` in `data/raw/` next to the v2 export and run
`PYTHONPATH=src python -m amr.make_v3`. Notebooks 01 and 03 make the same files on Colab (`DATA_VERSION = "v3"`).
DRIAMS-B/C/D have no workstation field, so hygiene samples cannot be removed there.

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Repository layout

```
configs/     YAML experiment configs (seed, pair, model, split)
src/amr/     data loading, splits, metrics, models; rqc.py = RQ (c) pipeline; uncertainty.py = RQ (d) pipeline
notebooks/   numbered in run order (see below)
tests/       unit tests (splits, metrics)
data/        raw/ and processed/ (git-ignored), splits/ (committed), *.npz site exports (git-ignored)
results/     one folder per experiment: weis2022_v2/, rqC/, rqC_v1/; v3 outputs under v3/ (incl. v3/uncertainty/)
poster/      A0 poster (Gemini beamerposter theme)
docs/        project brief
```

| Notebook | What it does | Output |
|---|---|---|
| `00_download_driams_colab` | Download DRIAMS from Dryad (Colab) | Drive / `data/raw/` |
| `01_baselines_colab` | First baselines, EDA, patient-level splits (v3: hygiene samples dropped) | `data/splits/DRIAMS-A_v3/` |
| `02_weis2022_tuning_colab` | Weis et al. nested-CV tuning (LogReg, LightGBM, MLP); same as `python -m amr.tune` | `results/weis2022_v3/` |
| `03_export_pairs_colab` | Export the 3 pairs from DRIAMS-A with split labels | `data/processed/DRIAMS-A_v3/*.npz` |
| `04_export_other_sites` | Export DRIAMS-B/C/D 2018 test sets (label parsing fixed) | `data/*_cross_site.npz`, `data/*_combined.npz` |
| `05_rqC_first_pass` | First pass of RQ (c); superseded by `python -m amr.rqc` | `results/rqC_v1/` |
| `06_eda_spectra_story` | Simple EDA for the poster: spectra, species, hospitals, years; 5b = why hygiene samples were removed | `results/figures/eda/` |

**Conventions.** Notebooks are numbered in run order. No personal paths: set `DRIAMS_ROOT`
(folder containing DRIAMS-A/B/C/D) as an environment variable; everything else is relative to the
repo. Results go to `results/<experiment>/`, file names without spaces. Never commit data.

## Evaluation protocol

AUROC, **AUPRC**, sensitivity at clinically relevant specificity, and calibration
(reliability diagram, ECE, Brier score). Report mean ± std over seeds/folds, or bootstrap
CIs on the test set. See `src/amr/metrics.py`.

## Status and to-do (updated 10 Dec 2026)

Chosen research questions: **(b)** one model per pair vs. a shared model, and
**(c)** generalisation over time and across hospitals.

**Done**
- [x] Weis et al. (2022) baselines reproduced on DRIAMS-A for all 3 pairs (LogReg, LightGBM, MLP; nested 5-fold CV grouped by `case_no`). `results/weis2022_v2/`
- [x] RQ (c) first pass (temporal, cross-site, combined + recovery experiments). `results/rqC_v1/`, notebook 05
- [x] RQ (c) checks: DRIAMS-B/C/D labels verified (Lukas's parser reproduces our DRIAMS-A labels 100%). *K. pneumoniae* at DRIAMS-B is a failure to transfer, not a label bug, and the estimate is very uncertain (18 resistant isolates; e.g. LogReg AUROC 0.40 [0.24, 0.56]).
- [x] RQ (c) single pipeline `src/amr/rqc.py`: one implementation for all tables, tuned v2 models only, LightGBM few-shot fix (`min_child_samples=3`), bootstrap 95% CIs, no-skill AUPRC next to every AUPRC.
- [x] Repo cleanup: one export notebook (04), numbered notebooks, `results/rqC_v1/`, no hard-coded paths.

**Next (in this order)**
1. [ ] **Finish the RQ (c) run** (`PYTHONPATH=src python -m amr.rqc`, about 1 h) and check `results/rqC/table_*.csv` against `results/rqC_v1/`. Replace the first-pass figures with figures from `results/rqC/`.
2. [ ] **RQ (c) temporal leakage:** rerun with `--drop-locked-test` (keeps our locked DRIAMS-A test spectra out of training), or state in the limitations that the temporal test overlaps the tuning data.
3. [ ] **Shortcut test:** can a model predict hospital (and year) from the spectrum alone? Supports the RQ (c) story.
4. [ ] **RQ (b):** shared model across the 3 pairs (species/drug as inputs, or a multi-output network) vs. the per-pair models, on the same splits. This is also our second method family.
5. [ ] **Interpretability (two analyses):** SHAP on LightGBM and L1-LogReg coefficients over m/z. Check for the MRSA PSM-mec peak near m/z 2415, and whether important regions are stable across folds, years and sites.
6. [ ] **Calibration:** recalibrate (Platt or isotonic, fitted on inner folds); reliability diagrams, ECE and Brier before/after, within DRIAMS-A and at B/C/D (predictions saved in `results/rqC/preds/`).
7. [ ] **Final test-set evaluation:** run once, after everything is frozen, with bootstrap 95% CIs.
8. [x] **Explain the gap to Weis et al.:** explained by the hospital-hygiene samples (notebook 06, 5b). Fixed in data version v3; every result is being re-run on v3 (`python -m amr.tune`, then `rqc`, `rqb`, `shortcut`, `calibration`).
9. [ ] **RQ (d) uncertainty** (`src/amr/uncertainty.py`): LightGBM bootstrap ensemble (K=10) and MLP deep ensemble (K=5), Platt-calibrated, with label-conditional conformal prediction (alpha 0.05). Selective prediction: coverage at 5% error for single-model confidence vs ensemble total / epistemic uncertainty vs conformal confidence, within DRIAMS-A and under the RQ (c) shifts; does epistemic uncertainty rise at B/C/D, and does conformal coverage break there? Needs the v3 data and tuned v3 baselines (`make_v3`, then `tune`) and `data/*_cross_site.npz`. Check the pipeline first with `--smoke` (synthetic data, about 15 s), then time one unit (`--settings within_A --pairs S_aureus_oxacillin`) before the full run. The full run is resumable per unit.
10. [ ] **Poster** (A0, Gemini theme) with a limitations panel (single country, replicate spectra, small external sites, calibration under shift).
11. [ ] **Reproducibility:** fill in the table below with one command per poster figure/table.

## Reproducing results

<!-- Fill in: one command per figure/table in the poster. -->

| Output | Command |
|--------|---------|
| v3 dataset (`data/processed/DRIAMS-A_v3/`) | `PYTHONPATH=src python -m amr.make_v3` |
| Baselines (`results/weis2022_v3/`) | `PYTHONPATH=src python -m amr.tune` |
| RQ (c) tables (`results/v3/rqC/table_*.csv`) | `PYTHONPATH=src python -m amr.rqc --shared` |
| RQ (b) table (`results/v3/rqB/table_rqb.csv`) | `PYTHONPATH=src python -m amr.rqb` |
| Shortcut test, calibration (`results/v3/shortcut/`, `results/v3/calibration/`) | `PYTHONPATH=src python -m amr.shortcut`, `python -m amr.calibration` |
| Peak overlap: resistance vs hospital vs hygiene, m/z 2415, dropping hospital bins (`results/v3/importance/`) | `PYTHONPATH=src python -m amr.importance` |
| Final test set (`results/weis2022_v3/DRIAMS-A/test_results.csv`), once | `PYTHONPATH=src python -m amr.tune --evaluate-test` |
| RQ (d) uncertainty (`results/v3/uncertainty/table_*.csv`, `fig_*.png`) | `PYTHONPATH=src python -m amr.uncertainty` |
| _TBD_  | _TBD_   |

## Team

<!-- Add team member names -->

## References

1. C. Weis et al., "Direct antimicrobial resistance prediction from clinical MALDI-TOF mass spectra using machine learning", *Nature Medicine* 28:164–174, 2022.
2. C. Weis et al., "Topological and kernel-based microbial phenotype prediction from MALDI-TOF mass spectra", *Bioinformatics* (ISMB), 2020.
3. A. Guerrero-López et al., "Automatic antibiotic resistance prediction in *Klebsiella pneumoniae* based on MALDI-TOF mass spectra", *Eng. Appl. of AI*, 2023.
4. G. Visonà et al., "Multimodal learning in clinical proteomics: enhancing antimicrobial resistance prediction models with chemical information", *Bioinformatics*, 2023.
