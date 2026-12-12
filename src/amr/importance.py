"""Do resistance and hospital use the same peaks? (interpretability for RQ b/c)

For each species-drug pair, which m/z bins matter for
  resistance : L1 logistic regression |coefficients| and LightGBM mean |SHAP|, fitted on each of the 5 outer folds
               of the DRIAMS-A dev set (v3), so we also see how stable the important bins are across folds
  hospital   : LightGBM mean |SHAP| for telling DRIAMS-A/B/C/D apart from the spectrum (2018 spectra, no labels)
  hygiene    : LightGBM mean |SHAP| for telling hospital-hygiene from clinical isolates, resistant isolates only
               (needs the v2 export + data/raw/<year>_strat.csv, because v3 has no hygiene samples)
Then:
  overlap    : share of the top-k resistance bins that lie within +-2 bins (6 Da) of a top-k hospital (or hygiene)
               bin, against chance = k bins drawn at random with big peaks more likely (intensity-weighted)
  m/z 2415   : rank of the MRSA (PSM-mec) peak for S. aureus
  ablation   : drop the top-k hospital bins and refit the resistance model. Does the cross-site AUROC
               (A 2018 -> B/C/D) go up, and what does it cost within DRIAMS-A? Control: drop k random
               intensity-weighted bins. The hospital bins are found from unlabelled B/C/D spectra (no resistance
               labels), which a hospital could do before deploying a model.

LightGBM uses the tuned v3 settings if results/weis2022_v3 has them, else gbdt / 0.1 / 200 trees (what tuning chose
in almost every fold). SHAP values come from LightGBM itself (pred_contrib), no extra package.

Output: results/v3/importance/ (importance_<pair>.csv, overlap.csv, stability.csv, mz2415.csv, ablation.csv,
importance_<pair>.png, overlap.png, ablation.png)
Usage (repo root):  PYTHONPATH=src python -m amr.importance            # resumes finished pairs
                    PYTHONPATH=src python -m amr.importance --no-ablation
"""
import argparse
import json
import time
import warnings

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from amr.config import A_DIR, PARAMS_CSV, ROOT, VERSION, XSITE_DIR, results_dir
from amr.metrics import bootstrap_ci

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
NAMES = {"S_aureus_oxacillin": "S. aureus / oxacillin", "E_coli_ceftriaxone": "E. coli / ceftriaxone",
         "K_pneumoniae_ceftriaxone": "K. pneumoniae / ceftriaxone"}
MZ = 2000 + 3 * np.arange(6000) + 1.5
SEED, TOP_K, TOL, C_L1 = 0, 100, 2, 0.05
DROP_K = [0, 50, 200, 1000]
LGBM_DEFAULT = {"boosting_type": "gbdt", "learning_rate": 0.1, "n_estimators": 200}
SMOKE = None  # --smoke N: N spectra per set and 30 trees, to test the code quickly


# ----------------------------------------------------------------------------- models
def lgbm_params(pair):
    if PARAMS_CSV.exists():
        fz = pd.read_csv(PARAMS_CSV)
        r = fz[(fz.pair == pair) & (fz.model == "lightgbm")]
        if len(r):
            r = r.iloc[0]
            return {"boosting_type": r.boosting_type, "learning_rate": float(r.learning_rate),
                    "n_estimators": int(r.n_estimators)}, "tuned (frozen_params.csv)"
    return dict(LGBM_DEFAULT), "default (gbdt, 0.1, 200 trees)"


def lgbm(params):
    p = {**params, "n_estimators": 30} if SMOKE else params
    return lgb.LGBMClassifier(**p, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1)


def l1_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", C=C_L1, solver="liblinear",
                                                              class_weight="balanced", random_state=SEED))


def shap_importance(model, X):
    """Mean |SHAP| per input bin (summed over classes for a multiclass model)."""
    c = model.booster_.predict(X, pred_contrib=True)
    F = X.shape[1]
    c = c.reshape(len(X), -1, F + 1) if c.shape[1] != F + 1 else c[:, None, :]
    return np.abs(c[:, :, :F]).mean(0).sum(0)


def sub(n, *arrays, seed=SEED):
    """Smoke test only: a random subset of n rows."""
    if not SMOKE or len(arrays[0]) <= n:
        return arrays
    i = np.sort(np.random.default_rng(seed).choice(len(arrays[0]), n, replace=False))
    return tuple(a[i] for a in arrays)


# ----------------------------------------------------------------------------- data
def dev_data(pair):
    z = np.load(A_DIR / f"{pair}.npz")
    dev = z["fold"].astype(str) == "dev"
    return sub(SMOKE, z["X"][dev].astype(np.float32), z["y"][dev].astype(int), z["group"][dev].astype(str))


def site_data(pair):
    from amr.shortcut import site_data as sd
    X, lab, grp = sd(pair)
    return sub(SMOKE, X, lab)


def hygiene_data(pair):
    v2 = ROOT / "data/processed/DRIAMS-A" / f"{pair}.npz"
    if not v2.exists() or not (ROOT / "data/raw/2018_strat.csv").exists():
        return None
    st = pd.concat([pd.read_csv(ROOT / f"data/raw/{y}_strat.csv", usecols=["code", "workstation"], dtype=str,
                                keep_default_na=False).assign(year=y) for y in ["2015", "2016", "2017", "2018"]])
    z = np.load(v2)
    m = pd.DataFrame({"year": z["year"].astype(str), "code": z["code"].astype(str), "y": z["y"].astype(int)})
    m = m.merge(st.drop_duplicates(["year", "code"]), on=["year", "code"], how="left")
    r = (m.y == 1).to_numpy()
    return sub(SMOKE, z["X"][r].astype(np.float32), (m.workstation[r] == "HospitalHygiene").to_numpy().astype(int))


# ----------------------------------------------------------------------------- overlap
def top(imp, k=TOP_K):
    """The k most important bins; bins with zero importance (e.g. dropped by the L1 penalty) never count."""
    idx = np.argsort(imp)[::-1][:k]
    return idx[imp[idx] > 0]


def near(a_idx, b_idx, tol=TOL):
    """Share of the bins in a_idx that lie within +-tol bins of a bin in b_idx."""
    mask = np.zeros(6000, bool)
    for i in b_idx:
        mask[max(0, i - tol):i + tol + 1] = True
    return float(mask[a_idx].mean())


def weighted_random_bins(weight, k, rng):
    w = np.clip(weight, 0, None) + 1e-12
    return rng.choice(6000, k, replace=False, p=w / w.sum())


def overlap_vs_chance(imp_a, imp_b, mean_spec, n=1000):
    rng = np.random.default_rng(SEED)
    obs = near(top(imp_a), top(imp_b))
    k_b = len(top(imp_b))
    null = np.array([near(top(imp_a), weighted_random_bins(mean_spec, k_b, rng)) for _ in range(n)])
    peak = mean_spec > np.median(mean_spec)
    return {"n_top_resistance_bins": len(top(imp_a)), "overlap": obs, "chance": float(null.mean()), "chance_95": float(np.quantile(null, 0.95)),
            "p_value": float((1 + (null >= obs).sum()) / (n + 1)),
            "spearman_peak_bins": float(spearmanr(imp_a[peak], imp_b[peak])[0])}


def rank_of(imp, mz, tol=TOL):
    b = int(np.argmin(abs(MZ - mz)))
    best = b - tol + int(np.argmax(imp[b - tol:b + tol + 1]))
    return int((imp > imp[best]).sum() + 1)


# ----------------------------------------------------------------------------- per pair
def importances(pair, out):
    f = out / f"importance_{pair}.npz"
    if f.exists():
        return dict(np.load(f, allow_pickle=True))
    t0 = time.time()
    params, src = lgbm_params(pair)
    X, y, g = dev_data(pair)
    shap_f, coef_f, n_nonzero = [], [], []
    p_s, p_l = np.zeros(len(y)), np.zeros(len(y))
    for k, (tr, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g)):
        m = lgbm(params).fit(X[tr], y[tr])
        p_s[va] = m.predict_proba(X[va])[:, 1]
        shap_f.append(shap_importance(m, X[va]))
        lr = l1_logreg().fit(X[tr], y[tr])
        p_l[va] = lr.predict_proba(X[va])[:, 1]
        coef_f.append(np.abs(lr[-1].coef_[0]))
        n_nonzero.append(int((coef_f[-1] > 0).sum()))
        print(f"   {pair} fold {k}: resistance models fitted ({time.time() - t0:.0f}s)", flush=True)
    Xs, lab = site_data(pair)
    hosp = shap_importance(lgbm(LGBM_DEFAULT).fit(Xs, lab), Xs)
    hd = hygiene_data(pair)
    hyg = shap_importance(lgbm(LGBM_DEFAULT).fit(*hd), hd[0]) if hd is not None else np.full(6000, np.nan)
    res = {"shap_folds": np.array(shap_f), "coef_folds": np.array(coef_f), "hospital": hosp, "hygiene": hyg,
           "mean_spectrum": X.mean(0), "auroc_lgbm": roc_auc_score(y, p_s), "auroc_l1": roc_auc_score(y, p_l),
           "n_nonzero_l1": np.array(n_nonzero), "lgbm_params": json.dumps(params), "lgbm_source": src}
    np.savez_compressed(f, **res)
    print(f"   {pair}: importances done, CV AUROC LightGBM {res['auroc_lgbm']:.3f}, L1-LogReg {res['auroc_l1']:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return res


def ablation(pair, hosp_imp, mean_spec, n_boot):
    """Drop the top-k hospital bins (or k random intensity-weighted bins), refit, score within A and A -> B/C/D."""
    from amr.rqc import load_shift
    params, _ = lgbm_params(pair)
    X_src, y_src, X_t, y_t, s_t, _ = load_shift(pair, "cross_site")
    X_src, y_src = sub(SMOKE, X_src, y_src)
    X, y, g = dev_data(pair)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
    rng = np.random.default_rng(SEED)
    rows = []
    for k in DROP_K:
        for kind in (["hospital bins"] if k == 0 else ["hospital bins", "random bins"]):
            drop = (top(hosp_imp, k) if kind == "hospital bins" else weighted_random_bins(mean_spec, k, rng)) if k else []
            keep = np.setdiff1d(np.arange(6000), drop)
            p = lgbm(params).fit(X_src[:, keep], y_src).predict_proba(X_t[:, keep])[:, 1]
            _, lo, hi = bootstrap_ci(y_t, p, roc_auc_score, n_boot=n_boot, seed=SEED)
            within = np.zeros(len(y))
            if kind == "hospital bins":   # the within-A cost is only needed for the hospital bins
                for tr, va in folds:
                    within[va] = lgbm(params).fit(X[tr][:, keep], y[tr]).predict_proba(X[va][:, keep])[:, 1]
            rows.append({"pair": pair, "dropped": kind if k else "none", "k": k,
                         "cross_site_auroc": roc_auc_score(y_t, p), "cross_site_lo": lo, "cross_site_hi": hi,
                         "within_A_cv_auroc": roc_auc_score(y, within) if kind == "hospital bins" else np.nan})
            r = rows[-1]
            print(f"   {pair} drop {k:4d} {r['dropped']:13s}: A->B/C/D {r['cross_site_auroc']:.3f} [{lo:.3f}, {hi:.3f}]"
                  f"  within A {r['within_A_cv_auroc']:.3f}", flush=True)
    return rows


# ----------------------------------------------------------------------------- figures
def plot_pair(pair, r, out):
    zoom = (MZ > 2000) & (MZ < 12000)
    tracks = [("mean spectrum (DRIAMS-A dev)", r["mean_spectrum"], "grey"),
              ("resistance: LightGBM |SHAP|", r["shap_folds"].mean(0), "tab:red"),
              ("resistance: L1-LogReg |coef|", r["coef_folds"].mean(0), "darkred"),
              ("hospital (A/B/C/D): |SHAP|", r["hospital"], "tab:blue")]
    if not np.isnan(r["hygiene"]).all():
        tracks.append(("hygiene vs clinical: |SHAP|", r["hygiene"], "tab:purple"))
    fig, axes = plt.subplots(len(tracks), 1, figsize=(12, 1.6 * len(tracks) + 0.6), sharex=True)
    res_top = top(r["shap_folds"].mean(0))
    for ax, (name, v, col) in zip(axes, tracks):
        ax.plot(MZ[zoom], v[zoom] / (v[zoom].max() or 1), lw=0.6, color=col)
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
        ax.set_yticks([])
        for i in res_top:
            if zoom[i]:
                ax.axvline(MZ[i], color="tab:red", lw=0.3, alpha=0.25)
        if pair == "S_aureus_oxacillin":
            ax.axvline(2415, color="k", ls="--", lw=0.6)
    axes[0].set_title(f"{NAMES[pair]}: which m/z bins matter (each track scaled to its maximum; light red lines = "
                      f"top {TOP_K} resistance bins)", fontsize=9)
    axes[-1].set_xlabel("m/z (Da)")
    plt.tight_layout()
    plt.savefig(out / f"importance_{pair}.png", dpi=200)
    plt.close()


def plot_overlap(ov, out):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    rows = ov[ov.resistance_model == "lgbm_shap"]
    labels = [f"{NAMES[p].split(' /')[0]}\nvs {w}" for p, w in zip(rows.pair, rows.compared_with)]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, 100 * rows.overlap, 0.4, color="tab:red", label=f"top-{TOP_K} resistance bins near a top-{TOP_K} bin of ...")
    ax.bar(x + 0.2, 100 * rows.chance, 0.4, color="lightgrey", label="chance (random bins, big peaks more likely)")
    ax.errorbar(x + 0.2, 100 * rows.chance, yerr=[np.zeros(len(rows)), 100 * (rows.chance_95 - rows.chance)],
                fmt="none", color="grey", capsize=3)
    ax.set(xticks=x, xticklabels=labels, ylabel="% of top resistance bins", ylim=(0, max(30, 130 * max(rows.overlap.max(), rows.chance_95.max()))),
           title="Do resistance models use the same peaks as hospital or sample-type models?")
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(out / "overlap.png", dpi=200)
    plt.close()


def plot_ablation(ab, out):
    fig, axes = plt.subplots(1, len(ab.pair.unique()), figsize=(4.2 * len(ab.pair.unique()), 3.4), squeeze=False)
    for ax, (pair, d) in zip(axes[0], ab.groupby("pair", sort=False)):
        for kind, col in [("hospital bins", "tab:blue"), ("random bins", "grey")]:
            e = pd.concat([d[d.dropped == "none"], d[d.dropped == kind]]).sort_values("k")
            ax.errorbar(e.k + (0 if kind == "hospital bins" else 0.06 * e.k), e.cross_site_auroc,
                        yerr=[e.cross_site_auroc - e.cross_site_lo, e.cross_site_hi - e.cross_site_auroc],
                        marker="o", color=col, capsize=2, label=f"A -> B/C/D, {kind} dropped")
        w = pd.concat([d[d.dropped == "none"], d[d.dropped == "hospital bins"]]).sort_values("k")
        ax.plot(w.k, w.within_A_cv_auroc, marker="s", ls="--", color="tab:green", label="within A (CV), hospital bins dropped")
        ax.set(xscale="symlog", xticks=DROP_K, xticklabels=[str(k) for k in DROP_K], xlabel="bins dropped",
               ylabel="AUROC", title=NAMES[pair].split(" /")[0])
    axes[0][0].legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    plt.savefig(out / "ablation.png", dpi=200)
    plt.close()


# ----------------------------------------------------------------------------- main
def main():
    global SMOKE
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=PAIRS)
    ap.add_argument("--out", default=str(results_dir("importance")))
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--smoke", type=int, default=None, help="test the code on N spectra per set, 30 trees")
    a = ap.parse_args()
    SMOKE = a.smoke
    out = __import__("pathlib").Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(a), "version": VERSION, "top_k": TOP_K, "tolerance_bins": TOL,
                                                 "C_l1": C_L1, "drop_k": DROP_K, "seed": SEED}, indent=2))
    ov_rows, st_rows, mz_rows, ab_rows = [], [], [], []
    for pair in a.pairs:
        print(f"\n== {pair}", flush=True)
        r = importances(pair, out)
        res = {"lgbm_shap": r["shap_folds"].mean(0), "l1_coef": r["coef_folds"].mean(0)}
        ms = r["mean_spectrum"]
        imp_df = pd.DataFrame({"mz": MZ, "mean_intensity": ms, **res, "hospital_shap": r["hospital"],
                               "hygiene_shap": r["hygiene"]})
        imp_df.to_csv(out / f"importance_{pair}.csv", index=False)
        for rm, v in res.items():
            for w, other in [("hospital", r["hospital"]), ("hygiene", r["hygiene"])]:
                if np.isnan(other).all():
                    continue
                ov_rows.append({"pair": pair, "resistance_model": rm, "compared_with": w, **overlap_vs_chance(v, other, ms)})
            folds = r["shap_folds"] if rm == "lgbm_shap" else r["coef_folds"]
            pairs_ = [(i, j) for i in range(len(folds)) for j in range(i + 1, len(folds))]
            st_rows.append({"pair": pair, "resistance_model": rm,
                            "top_bins_shared_between_folds": np.mean([near(top(folds[i]), top(folds[j])) for i, j in pairs_]),
                            "cv_auroc": float(r["auroc_lgbm"] if rm == "lgbm_shap" else r["auroc_l1"]),
                            "l1_nonzero_bins": int(np.mean(r["n_nonzero_l1"])) if rm == "l1_coef" else np.nan})
        if pair == "S_aureus_oxacillin":
            mz_rows += [{"pair": pair, "importance": n, "rank_of_mz_2415": rank_of(v, 2415), "of": 6000}
                        for n, v in [*res.items(), ("hospital_shap", r["hospital"]), ("hygiene_shap", r["hygiene"])]
                        if not np.isnan(v).all()]
        plot_pair(pair, r, out)
        if not a.no_ablation:
            f = out / f"ablation_{pair}.csv"
            if not f.exists():
                pd.DataFrame(ablation(pair, r["hospital"], ms, a.n_boot)).to_csv(f, index=False)
            ab_rows += pd.read_csv(f).to_dict("records")
    ov = pd.DataFrame(ov_rows)
    ov.to_csv(out / "overlap.csv", index=False)
    pd.DataFrame(st_rows).to_csv(out / "stability.csv", index=False)
    if mz_rows:
        pd.DataFrame(mz_rows).to_csv(out / "mz2415.csv", index=False)
    plot_overlap(ov, out)
    print("\nOverlap of the top resistance bins with hospital / hygiene bins\n", ov.round(3).to_string(index=False))
    print("\nStability across the 5 folds\n", pd.DataFrame(st_rows).round(3).to_string(index=False))
    if mz_rows:
        print("\nRank of m/z 2415 (S. aureus)\n", pd.DataFrame(mz_rows).to_string(index=False))
    if ab_rows:
        ab = pd.DataFrame(ab_rows)
        ab.to_csv(out / "ablation.csv", index=False)
        plot_ablation(ab, out)
        print("\nDropping hospital bins\n", ab.round(3).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
