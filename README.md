# Predicting antibiotic resistance from MALDI-TOF spectra

Project 1 for Machine Learning in Healthcare (UC3M, December 2026).
Team: Collin Martin, Lukas Juranek, Silvia Andreeva.

## What this project is about

A MALDI-TOF mass spectrometer identifies the bacteria in a sample within minutes, but the test that tells
doctors which antibiotic will work takes another one to three days. We tried to predict resistance directly
from the spectrum, using the public DRIAMS data and following Weis et al. (2022).

We looked at three species and drug pairs: *S. aureus* with oxacillin (MRSA), *E. coli* with ceftriaxone and
*K. pneumoniae* with ceftriaxone. Our questions were:

1. **Baseline:** can we reproduce the logistic regression, LightGBM and MLP results of the paper?
2. **Research question B:** is one model per pair better than one shared model for all pairs?
3. **Research question C:** how well do the models hold up over time and at other hospitals, and can a bit of
   local data fix it?
4. **Uncertainty:** are the predicted probabilities reliable enough to know when not to trust the model?

## Data

DRIAMS has spectra from four Swiss hospitals: DRIAMS-A from 2015 to 2018 and DRIAMS-B, C and D from 2018. Each
spectrum is 6000 numbers, the intensities in 3 Da bins from 2 to 20 kDa. A spectrum counts as resistant if the
lab result was R or I.

Two things we changed while working on it:

- **We removed the hospital hygiene samples from DRIAMS-A.** These are screening swabs grown on special media,
  so almost all of them are resistant, and a model can recognise them from the spectrum. Keeping them made our
  scores look better than the paper. The paper removes them too.
- **All splits are grouped by patient,** so the same patient is never in training and testing.

This cleaned version of the data is called v3 in the code. The data itself is not in the repository because it
is too big. It can be downloaded from Dryad, doi:10.5061/dryad.bzkh1899q.

## Project structure

```
notebooks/
  download_driams_colab.ipynb    download DRIAMS on Colab
  baselines_colab.ipynb          read the raw data, labels and the patient grouped splits
  export_pairs_colab.ipynb       export the three pairs from DRIAMS-A
  export_other_sites.ipynb       export the DRIAMS-B, C and D test sets
  weis2022_tuning_colab.ipynb    the hyperparameter search of the paper, as a notebook
  eda_spectra_story.ipynb        data exploration: what the spectra look like, hospitals, years,
                                 and why we removed the hygiene samples (section 5b)
src/amr/
  config.py         paths and the data version
  data.py, labels.py, splits.py, metrics.py    small helpers
  make_v3.py        builds the cleaned data: no hygiene samples, new split grouped by patient
  tune.py           baselines: nested 5 fold cross validation with a grouped search
  mlp.py            the MLP we use everywhere
  rqb.py            research question B: shared model against one model per pair
  rqc.py            research question C: time, hospital and combined shift, and the recovery methods
  rqc_figures.py    figures for research question C
  rqc_interp.py     can a classifier tell the time periods or hospitals apart
  shortcut.py       how well the hospital and the year can be predicted from a spectrum
  calibration.py    calibration of the probabilities, inside DRIAMS-A and after a shift
  importance.py     which m/z bins matter for resistance and for the hospital
  uncertainty.py    uncertainty: ensembles, conformal prediction and selective prediction, inside
                    DRIAMS-A and after a shift
  poster_figs.py    the other figures on the poster
data/splits/DRIAMS-A_v3/   the train and test split of every pair
results/
  weis2022_v3/      baseline results and the tuned settings
  v3/               results of every research question, one folder each (incl. uncertainty/), plus figures/
  figures/eda/      figures from the data exploration notebook
tests/              small tests for the splits and metrics
run_all_v3.sh       runs every step after tuning in one go
run_uncertainty.py  runs the uncertainty pipeline
poster/             the final poster
```

## How to run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the exported DRIAMS-A files in `data/processed/DRIAMS-A/`, the other hospitals in `data/`, and the DRIAMS id
files `<year>_strat.csv` in `data/raw/`. Then from the repository folder:

```bash
PYTHONPATH=src python -m amr.make_v3          # cleaned data and splits
PYTHONPATH=src python -m amr.tune             # baselines, takes about an hour
bash run_all_v3.sh                            # research questions B and C, calibration, peaks
PYTHONPATH=src python -m amr.uncertainty      # uncertainty (results/v3/uncertainty/)
PYTHONPATH=src python -m amr.poster_figs      # poster figures
PYTHONPATH=src python -m amr.tune --evaluate-test   # final test set, run only once at the end
```

## Main results

- **Baseline:** we get the same AUROC as the paper for *S. aureus*, 0.77 to 0.80, and *E. coli*, 0.68 to 0.74.
  *K. pneumoniae* is lower, 0.59. With the hygiene samples kept in, the scores went up to 0.79 to 0.89, which
  was only a shortcut.
- **Research question B:** one shared model is never better than one model per pair, inside DRIAMS-A or after a
  shift. Logistic regression loses the most.
- **Research question C:** a new hospital costs up to 0.21 AUROC, a new year costs little. Simple fixes like
  z score alignment or a few local labels only help in some cases. The hospital can be read from a spectrum
  almost perfectly, but resistance and hospital use different peaks.
- **Calibration:** the raw probabilities are off, but recalibrating fixes them inside DRIAMS-A. After a shift
  this only works with about 50 labelled samples from the new hospital.

## Reference

C. Weis et al., "Direct antimicrobial resistance prediction from clinical MALDI-TOF mass spectra using machine
learning", Nature Medicine 28, 164 to 174, 2022.
