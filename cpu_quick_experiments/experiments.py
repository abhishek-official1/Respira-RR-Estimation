"""Small CPU-only postprocessing experiments on saved RR predictions."""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT = Path(__file__).resolve().parents[1]
TABLES = PROJECT / "Data" / "rr_uncertainty_exports" / "rr_uncertainty_cpu_results" / "tables"
COLUMNS = [
    "dataset", "subject_id", "record_id", "start_sec", "window_sec",
    "reference_rr_bpm", "pred_ensemble", "pred_sd_total", "rqi_composite",
    "ecg_sqi_composite", "ppg_sqi_composite", "ecg_ppg_disagreement", "ood_score",
]
RISK_FEATURES = [
    "pred_sd_total", "rqi_composite", "ecg_sqi_composite",
    "ppg_sqi_composite", "ecg_ppg_disagreement", "ood_score",
]


def causal_smooth(frame: pd.DataFrame, alpha: float = 0.5) -> np.ndarray:
    """EMA using current/past predictions; reset between records and after gaps."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    ordered = frame.reset_index(drop=True).sort_values(
        ["dataset", "subject_id", "record_id", "start_sec"], kind="stable"
    )
    out = np.empty(len(ordered), dtype=float)
    for _, group in ordered.groupby(["dataset", "subject_id", "record_id"], sort=False):
        prior, prior_start = None, None
        for row in group.itertuples():
            start = float(row.start_sec)
            pred = float(row.pred_ensemble)
            gap = start - prior_start if prior_start is not None else math.inf
            if prior is None or not (0 < gap <= float(row.window_sec)):
                value = pred
            else:
                value = alpha * pred + (1 - alpha) * prior
            out[row.Index] = value
            prior, prior_start = value, start
    return out


def subject_mae(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    errors = np.abs(np.asarray(prediction) - frame["reference_rr_bpm"].to_numpy())
    groups = (frame["dataset"].astype(str) + "|" + frame["subject_id"].astype(str)).to_numpy()
    return float(pd.DataFrame({"group": groups, "error": errors}).groupby("group").error.mean().mean())


def paired_subject_bootstrap(frame: pd.DataFrame, baseline: np.ndarray,
                             candidate: np.ndarray, n_boot: int = 2000,
                             seed: int = 20261008) -> dict:
    """Bootstrap paired MAE improvements over subjects, not overlapping windows."""
    groups = (frame.dataset.astype(str) + "|" + frame.subject_id.astype(str)).to_numpy()
    reference = frame.reference_rr_bpm.to_numpy(dtype=float)
    delta = np.abs(np.asarray(baseline) - reference) - np.abs(np.asarray(candidate) - reference)
    by_subject = pd.DataFrame({"group": groups, "delta": delta}).groupby("group").delta.mean().to_numpy()
    rng = np.random.default_rng(seed)
    sampled = rng.choice(by_subject, size=(n_boot, len(by_subject)), replace=True).mean(axis=1)
    return {
        "subjects": len(by_subject),
        "mean_subject_mae_improvement": float(by_subject.mean()),
        "improved_subject_fraction": float((by_subject > 0).mean()),
        "bootstrap_95_ci": [float(x) for x in np.quantile(sampled, [0.025, 0.975])],
    }


def selective_metrics(frame: pd.DataFrame, score: np.ndarray, coverage: float) -> dict:
    """Retain the lowest risk scores at a requested evaluation coverage."""
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    score = np.asarray(score, dtype=float)
    if len(score) != len(frame) or not np.isfinite(score).all():
        raise ValueError("score must be finite and match frame length")
    count = max(1, math.ceil(coverage * len(frame)))
    retained = np.argsort(score, kind="stable")[:count]
    errors = np.abs(
        frame["prediction"].to_numpy(dtype=float)[retained]
        - frame["reference_rr_bpm"].to_numpy(dtype=float)[retained]
    )
    kept = frame.iloc[retained]
    return {
        "requested_coverage": coverage,
        "coverage": count / len(frame),
        "n_retained": count,
        "subjects_retained": int(kept.subject_id.nunique()),
        "mae": float(errors.mean()),
        "subject_mae": subject_mae(kept, kept["prediction"].to_numpy()),
        "within_2": float((errors < 2).mean()),
        "severe_error_rate_ge_5": float((errors >= 5).mean()),
    }


def risk_model() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("classify", LogisticRegression(max_iter=200, solver="liblinear")),
    ])


def subject_weights(frame: pd.DataFrame) -> np.ndarray:
    groups = frame.dataset.astype(str) + "|" + frame.subject_id.astype(str)
    counts = groups.map(groups.value_counts()).to_numpy(dtype=float)
    weights = 1 / counts
    return weights / weights.mean()


def crossfit_risk(frame: pd.DataFrame, deadline: float) -> np.ndarray:
    target = (np.abs(frame.pred_ensemble - frame.reference_rr_bpm) >= 5).astype(int)
    groups = frame.dataset.astype(str) + "|" + frame.subject_id.astype(str)
    features = frame[RISK_FEATURES].replace([np.inf, -np.inf], np.nan)
    scores = np.empty(len(frame), dtype=float)
    for train, test in GroupKFold(n_splits=5).split(features, target, groups):
        if time.monotonic() > deadline:
            raise TimeoutError("CPU experiment time budget exceeded")
        model = risk_model()
        model.fit(features.iloc[train], target.iloc[train],
                  classify__sample_weight=subject_weights(frame.iloc[train]))
        scores[test] = model.predict_proba(features.iloc[test])[:, 1]
    return scores


def risk_auc(frame: pd.DataFrame, score: np.ndarray) -> dict:
    target = (np.abs(frame.prediction - frame.reference_rr_bpm) >= 5).astype(int)
    if target.nunique() < 2:
        return {"auroc": None, "auprc": None}
    return {
        "auroc": float(roc_auc_score(target, score)),
        "auprc": float(average_precision_score(target, score)),
    }


def load_outputs(split: str) -> pd.DataFrame:
    path = TABLES / f"per_window_outputs_{split}.parquet"
    frame = pd.read_parquet(path, columns=COLUMNS)
    frame = frame.loc[np.isfinite(frame.reference_rr_bpm) & np.isfinite(frame.pred_ensemble)].copy()
    return frame.reset_index(drop=True)


def run(output: Path, budget_seconds: int = 120) -> dict:
    if not 1 <= budget_seconds <= 1800:
        raise ValueError("budget_seconds must be between 1 and 1800")
    started = time.monotonic()
    deadline = started + budget_seconds
    internal = load_outputs("internal")
    external = load_outputs("external")
    if time.monotonic() > deadline:
        raise TimeoutError("CPU experiment time budget exceeded")

    # Choose the smoother on internal subjects only. External data are used once for audit.
    candidates = {"original": internal.pred_ensemble.to_numpy(dtype=float)}
    for alpha in (0.5, 0.75):
        candidates[f"ema_{alpha}"] = causal_smooth(internal, alpha)
    internal_smoothing = [
        {"method": name, "mae": float(np.mean(np.abs(pred - internal.reference_rr_bpm))),
         "subject_mae": subject_mae(internal, pred)}
        for name, pred in candidates.items()
    ]
    chosen = min(internal_smoothing, key=lambda row: row["subject_mae"])["method"]
    external_candidates = {"original": external.pred_ensemble.to_numpy(dtype=float)}
    for alpha in (0.5, 0.75):
        external_candidates[f"ema_{alpha}"] = causal_smooth(external, alpha)
    external_smoothing = [
        {"method": name, "mae": float(np.mean(np.abs(pred - external.reference_rr_bpm))),
         "subject_mae": subject_mae(external, pred), "selected_on_internal": name == chosen}
        for name, pred in external_candidates.items()
    ]

    # Risk model predicts severe error, with subject-separated out-of-fold internal scores.
    internal_risk = crossfit_risk(internal, deadline)
    if time.monotonic() > deadline:
        raise TimeoutError("CPU experiment time budget exceeded")
    model = risk_model()
    target = (np.abs(internal.pred_ensemble - internal.reference_rr_bpm) >= 5).astype(int)
    model.fit(internal[RISK_FEATURES].replace([np.inf, -np.inf], np.nan), target,
              classify__sample_weight=subject_weights(internal))
    external_risk = model.predict_proba(
        external[RISK_FEATURES].replace([np.inf, -np.inf], np.nan))[:, 1]
    rows = []
    for split, frame, learned in (("internal_oof", internal, internal_risk),
                                  ("external", external, external_risk)):
        evaluation = frame.assign(prediction=frame.pred_ensemble)
        for method, score in (("uncertainty_sd", frame.pred_sd_total.to_numpy(dtype=float)),
                              ("subject_cv_risk", learned)):
            for coverage in (1.0, 0.9, 0.8, 0.7):
                rows.append({"split": split, "method": method,
                             **selective_metrics(evaluation, score, coverage),
                             **risk_auc(evaluation, score)})

    # A usable threshold comes from internal out-of-fold scores only.
    threshold = float(np.quantile(internal_risk, 0.8))
    keep = external_risk <= threshold
    external_errors = np.abs(external.pred_ensemble - external.reference_rr_bpm).to_numpy()
    fixed_threshold = {
        "threshold_from_internal": threshold,
        "external_coverage": float(keep.mean()),
        "external_n_retained": int(keep.sum()),
        "external_mae": float(external_errors[keep].mean()) if keep.any() else None,
        "external_subject_mae": subject_mae(
            external.loc[keep], external.loc[keep, "pred_ensemble"].to_numpy()) if keep.any() else None,
    }
    sd_threshold = float(np.quantile(internal.pred_sd_total, 0.8))
    sd_keep = external.pred_sd_total.to_numpy() <= sd_threshold
    fixed_sd_threshold = {
        "threshold_from_internal": sd_threshold,
        "external_coverage": float(sd_keep.mean()),
        "external_n_retained": int(sd_keep.sum()),
        "external_mae": float(external_errors[sd_keep].mean()) if sd_keep.any() else None,
        "external_subject_mae": subject_mae(
            external.loc[sd_keep], external.loc[sd_keep, "pred_ensemble"].to_numpy()) if sd_keep.any() else None,
    }
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "selective_results.csv", index=False)
    pd.DataFrame(internal_smoothing).to_csv(output / "smoothing_internal.csv", index=False)
    pd.DataFrame(external_smoothing).to_csv(output / "smoothing_external.csv", index=False)
    report = {
        "data": {"internal_rows": len(internal), "internal_subjects": internal.subject_id.nunique(),
                 "external_rows": len(external), "external_subjects": external.subject_id.nunique()},
        "smoother_selected_on_internal": chosen,
        "smoothing_paired_subjects": {
            "internal": paired_subject_bootstrap(internal, candidates["original"], candidates[chosen]),
            "external": paired_subject_bootstrap(external, external_candidates["original"],
                                                   external_candidates[chosen]),
        },
        "fixed_risk_threshold": fixed_threshold,
        "fixed_uncertainty_threshold": fixed_sd_threshold,
        "runtime_seconds": round(time.monotonic() - started, 3),
        "cpu_thread_limit": 1,
        "budget_seconds": budget_seconds,
    }
    (output / "run_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-seconds", type=int, default=120)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.budget_seconds), indent=2))
