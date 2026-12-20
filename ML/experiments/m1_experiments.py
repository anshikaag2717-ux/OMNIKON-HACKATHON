"""
M1 experiments: the evidence behind the V2 model design.

Answers, with the same fixed split as train.py:
  1. Does removing Gender change performance?
  2. Which GPA columns are worth keeping (configurations A-E)?
  3. Do non-GPA signals help find dropouts among students with GPA > 2.0?
  4. Does calibration (sigmoid / isotonic) or removing class weighting give
     more reliable probabilities?

Methodology
-----------
* Every *decision* is based on the training split only: 5-fold stratified
  cross-validation ("out-of-fold", OOF) scores. Calibration uses nested
  cross-validation, so a calibrator is never fitted and evaluated on the
  same students.
* The held-out test split is reported alongside, as confirmation only.
* Precision / recall / F1 are compared at a fixed review capacity (top 30%
  of students by score), so models with different probability scales are
  compared fairly.

Run from the repository root (needs requirements-dev.txt for the figures):
    python ML/experiments/m1_experiments.py

Outputs:
    ML/reports/m1_experiments.json
    ML/reports/figures/*.png
"""

import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold  # noqa: E402

ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ML_DIR))

import train as T  # noqa: E402

REPORT_OUT = ML_DIR / "reports" / "m1_experiments.json"
FIGURE_DIR = ML_DIR / "reports" / "figures"

COMPARISON_CAPACITY = 0.30   # share of students "flagged" for precision/recall/F1
SUBGROUP_CAPACITY = 0.20     # review capacity inside the GPA > 2.0 subgroup
BOOTSTRAP_SAMPLES = 1000

# Minimum validation improvement for a separate calibrator to be worth its extra complexity.
CALIBRATION_MIN_BRIER_GAIN = 0.001
CALIBRATION_MIN_LOG_LOSS_GAIN = 0.005

BASE_NUMERIC = tuple(c for c in T.ALL_NUMERIC if c not in ("GPA", "Semester_GPA", "CGPA"))
NO_GENDER = tuple(c for c in T.ALL_CATEGORICAL if c != "Gender")


def config(name, numeric, categorical, class_weight=None):
    return T.ModelConfig(version=name, numeric=tuple(numeric), categorical=tuple(categorical),
                         class_weight=class_weight, description=name)


# ------------------------------------------------------------
# Metric helpers
# ------------------------------------------------------------

def at_capacity(y, scores, share):
    y = np.asarray(y)
    k = int(round(share * len(y)))
    flagged = np.zeros(len(y), dtype=bool)
    flagged[np.argsort(-scores, kind="stable")[:k]] = True
    tp = (flagged & (y == 1)).sum()
    precision = tp / k
    recall = tp / y.sum()
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"share_flagged": share, "precision": T.r(precision), "recall": T.r(recall), "f1": T.r(f1)}


def metrics(y, scores):
    return {
        "roc_auc": T.r(roc_auc_score(y, scores)),
        "pr_auc": T.r(average_precision_score(y, scores)),
        "brier_score": T.r(brier_score_loss(y, scores)),
        "log_loss": T.r(log_loss(y, scores)),
        "ece_10_bins": T.r(T.expected_calibration_error(y, scores)),
        f"at_top_{int(COMPARISON_CAPACITY * 100)}pct": at_capacity(y, scores, COMPARISON_CAPACITY),
    }


def coefficients(model):
    names = model.named_steps["preprocessor"].get_feature_names_out()
    coefs = model.named_steps["classifier"].coef_[0]
    return {n.replace("numerical__", "").replace("categorical__", ""): T.r(c, 4) for n, c in zip(names, coefs)}


def evaluate_config(cfg, X_train, y_train, X_test, y_test, with_coefficients=True):
    oof = T.out_of_fold_scores(cfg, X_train, y_train)
    model = T.fit_model(cfg, X_train, y_train)
    test = T.predict_scores(model, cfg, X_test)
    block = {
        "numeric": list(cfg.numeric),
        "categorical": list(cfg.categorical),
        "class_weight": cfg.class_weight,
        "validation_oof": metrics(y_train, oof),
        "test": metrics(y_test, test),
    }
    if with_coefficients:
        block["coefficients"] = coefficients(model)
    return block, oof, test


# ------------------------------------------------------------
# 1 + 2. Gender removal and GPA configurations
# ------------------------------------------------------------

def gender_experiment(data):
    with_gender = replace(T.V1_LEGACY, version="v1 (with Gender)")
    without_gender = replace(T.V1_LEGACY, version="v1 without Gender", categorical=NO_GENDER)

    a, *_ = evaluate_config(with_gender, *data, with_coefficients=False)
    b, *_ = evaluate_config(without_gender, *data, with_coefficients=False)

    return {
        "description": "Original v1 configuration (class-balanced, all GPA columns) with and without Gender; nothing else changed.",
        "with_gender": a,
        "without_gender": b,
        "roc_auc_difference_without_minus_with": {
            "validation_oof": T.r(b["validation_oof"]["roc_auc"] - a["validation_oof"]["roc_auc"]),
            "test": T.r(b["test"]["roc_auc"] - a["test"]["roc_auc"]),
        },
    }


def gpa_experiment(data):
    configs = {
        "A_gpa_only": config("A", ["GPA"], []),
        "B_gpa_semester_gpa": config("B", ["GPA", "Semester_GPA"], []),
        "C_gpa_cgpa": config("C", ["GPA", "CGPA"], []),
        "D_gpa_semester_gpa_cgpa": config("D", ["GPA", "Semester_GPA", "CGPA"], []),
        "E_full_without_redundant_gpa": config("E", BASE_NUMERIC + ("GPA",), NO_GENDER),
        "E_variant_full_with_all_three_gpa": config("E-all3", BASE_NUMERIC + ("GPA", "Semester_GPA", "CGPA"), NO_GENDER),
        "E_variant_full_with_cgpa_instead_of_gpa": config("E-cgpa", BASE_NUMERIC + ("CGPA",), NO_GENDER),
    }

    results, oof_scores = {}, {}
    for name, cfg in configs.items():
        results[name], oof_scores[name], _ = evaluate_config(cfg, *data)

    return {
        "description": (
            "All configurations use unweighted Logistic Regression (the V2 setting) and the same split. "
            "A-D use the academic columns only; E adds every non-academic input except Gender."
        ),
        "results": results,
    }, oof_scores


# ------------------------------------------------------------
# 3. GPA > 2.0 subgroup
# ------------------------------------------------------------

def subgroup_experiment(X_train, y_train, X_test, y_test):
    gpa_only = config("A", ["GPA"], [])
    full = T.V2

    def capacity_recall(y, s):
        return at_capacity(y, s, SUBGROUP_CAPACITY)["recall"]

    def block(y, s_gpa, s_full, rng=None):
        out = {
            "students": int(len(y)),
            "dropouts": int(y.sum()),
            "dropout_rate": T.r(y.mean()),
            "gpa_only": {"roc_auc": T.r(roc_auc_score(y, s_gpa)),
                         f"recall_at_top_{int(SUBGROUP_CAPACITY * 100)}pct": capacity_recall(y, s_gpa)},
            "full_model_v2": {"roc_auc": T.r(roc_auc_score(y, s_full)),
                              f"recall_at_top_{int(SUBGROUP_CAPACITY * 100)}pct": capacity_recall(y, s_full)},
        }
        if rng is not None:
            auc_diffs, recall_diffs = [], []
            n = len(y)
            for _ in range(BOOTSTRAP_SAMPLES):
                idx = rng.integers(0, n, n)
                if y[idx].min() == y[idx].max():
                    continue
                auc_diffs.append(roc_auc_score(y[idx], s_full[idx]) - roc_auc_score(y[idx], s_gpa[idx]))
                recall_diffs.append(capacity_recall(y[idx], s_full[idx]) - capacity_recall(y[idx], s_gpa[idx]))
            out["paired_bootstrap_95ci"] = {
                "samples": len(auc_diffs),
                "roc_auc_difference_full_minus_gpa": [T.r(np.percentile(auc_diffs, 2.5)), T.r(np.percentile(auc_diffs, 97.5))],
                "recall_difference_full_minus_gpa": [T.r(np.percentile(recall_diffs, 2.5)), T.r(np.percentile(recall_diffs, 97.5))],
            }
        return out

    oof_gpa = T.out_of_fold_scores(gpa_only, X_train, y_train)
    oof_full = T.out_of_fold_scores(full, X_train, y_train)
    test_gpa = T.predict_scores(T.fit_model(gpa_only, X_train, y_train), gpa_only, X_test)
    test_full = T.predict_scores(T.fit_model(full, X_train, y_train), full, X_test)

    m_train = (X_train["GPA"] > 2.0).to_numpy()
    m_test = (X_test["GPA"] > 2.0).to_numpy()
    y_tr, y_te = np.asarray(y_train), np.asarray(y_test)

    return {
        "description": (
            "Students with GPA > 2.0 only. Compares ranking by GPA alone with the full V2 model. "
            f"Recall is measured if advisors review the top {int(SUBGROUP_CAPACITY * 100)}% of this subgroup."
        ),
        "validation_oof": block(y_tr[m_train], oof_gpa[m_train], oof_full[m_train], np.random.default_rng(T.RANDOM_STATE)),
        "test": block(y_te[m_test], test_gpa[m_test], test_full[m_test]),
    }


# ------------------------------------------------------------
# 4. Calibration
# ------------------------------------------------------------

def calibration_candidates():
    balanced = replace(T.V2, version="balanced", class_weight="balanced")
    inner = StratifiedKFold(5, shuffle=True, random_state=T.RANDOM_STATE)

    def calibrated(method):
        # ensemble=False: the calibrator is fitted on out-of-fold predictions of the
        # inner folds, then the base model is refitted on all rows it is given.
        return lambda: CalibratedClassifierCV(T.build_pipeline(balanced), method=method, cv=inner, ensemble=False)

    return {
        "balanced_uncalibrated": (balanced, lambda: T.build_pipeline(balanced)),
        "balanced_sigmoid": (balanced, calibrated("sigmoid")),
        "balanced_isotonic": (balanced, calibrated("isotonic")),
        "unweighted_uncalibrated": (T.V2, lambda: T.build_pipeline(T.V2)),
    }


def calibration_experiment(X_train, y_train, X_test, y_test):
    outer = T.cv_splitter()
    y_tr = np.asarray(y_train)
    results, oof_all, test_all = {}, {}, {}

    for name, (cfg, make) in calibration_candidates().items():
        Xc_train, Xc_test = T.model_frame(cfg, X_train), T.model_frame(cfg, X_test)

        oof = np.zeros(len(y_tr))
        for fit_idx, val_idx in outer.split(Xc_train, y_tr):
            est = make().fit(Xc_train.iloc[fit_idx], y_tr[fit_idx])
            oof[val_idx] = est.predict_proba(Xc_train.iloc[val_idx])[:, 1]

        test = make().fit(Xc_train, y_tr).predict_proba(Xc_test)[:, 1]
        oof_all[name], test_all[name] = oof, test

        results[name] = {
            "validation_nested_cv": {**metrics(y_tr, oof), "mean_predicted": T.r(oof.mean()),
                                     "reliability_table": T.calibration_table(y_tr, oof)},
            "test": {**metrics(y_test, test), "mean_predicted": T.r(test.mean()),
                     "reliability_table": T.calibration_table(y_test, test)},
        }

    best = min(results, key=lambda n: results[n]["validation_nested_cv"]["brier_score"])

    # Selection rule: keep the simplest option (one plain Logistic Regression, no
    # separate calibrator) unless a calibrated alternative beats it on validation
    # by more than a practically meaningful margin.
    simple = "unweighted_uncalibrated"
    v = {n: results[n]["validation_nested_cv"] for n in results}
    brier_gain = v[simple]["brier_score"] - v[best]["brier_score"]
    log_loss_gain = v[simple]["log_loss"] - v[best]["log_loss"]
    selected = best if (brier_gain > CALIBRATION_MIN_BRIER_GAIN or log_loss_gain > CALIBRATION_MIN_LOG_LOSS_GAIN) else simple

    return {
        "description": (
            "Features as V2. Outer 5-fold CV on the training split; calibrated models fit their "
            "calibrator with an inner 5-fold CV inside each outer training fold, so no calibrator is "
            "evaluated on students it was fitted on. Test split: confirmation only."
        ),
        "actual_dropout_rate_train": T.r(y_tr.mean()),
        "results": results,
        "lowest_validation_brier": best,
        "selection_rule": (
            f"Prefer '{simple}' (single model, coefficients directly explain the score) unless an "
            f"alternative improves validation Brier by more than {CALIBRATION_MIN_BRIER_GAIN} or "
            f"log loss by more than {CALIBRATION_MIN_LOG_LOSS_GAIN}."
        ),
        "validation_gain_of_best_over_simple": {"brier_score": T.r(brier_gain), "log_loss": T.r(log_loss_gain)},
        "selected": selected,
    }, oof_all, test_all


# ------------------------------------------------------------
# Figures
# ------------------------------------------------------------

def reliability_figure(y, scores_by_name, title, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")

    for name, scores in scores_by_name.items():
        table = T.calibration_table(y, scores)
        ax.plot([row["mean_predicted_probability"] for row in table],
                [row["observed_dropout_rate"] for row in table], marker="o", label=name)

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed dropout rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def score_distribution_figure(oof, y_train, path):
    bands = T.build_risk_bands(oof, y_train)
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.asarray(y_train)
    bins = np.linspace(0, 1, 41)
    ax.hist(oof[y == 0], bins=bins, alpha=0.6, label="Did not drop out")
    ax.hist(oof[y == 1], bins=bins, alpha=0.6, label="Dropped out")

    for band in bands[:-1]:
        ax.axvline(band["min_score"], color="black", linestyle="--")
        ax.text(band["min_score"], ax.get_ylim()[1] * 0.92, f" {band['name']} >= {band['min_score']:.2f}", fontsize=8)

    ax.set_xlabel("V2 score (out-of-fold, training split)")
    ax.set_ylabel("Students")
    ax.set_title("Score distribution and risk-band cut-offs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    df = T.load_data()
    X_train, X_test, y_train, y_test, test_ids = T.split_data(df)
    data = (X_train, y_train, X_test, y_test)

    gender = gender_experiment(data)
    gpa, gpa_oof = gpa_experiment(data)
    subgroup = subgroup_experiment(*data)
    calibration, cal_oof, cal_test = calibration_experiment(*data)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    reliability_figure(np.asarray(y_train), cal_oof, "Reliability (validation, nested CV)", FIGURE_DIR / "calibration_validation.png")
    reliability_figure(np.asarray(y_test), cal_test, "Reliability (held-out test)", FIGURE_DIR / "calibration_test.png")
    score_distribution_figure(gpa_oof["E_full_without_redundant_gpa"], y_train, FIGURE_DIR / "score_distribution.png")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": {
            "test_student_ids_sha256": T.fingerprint_ids(test_ids),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "methodology": __doc__.split("Methodology")[1].split("Run from")[0].strip(),
        "gender_removal": gender,
        "gpa_feature_configurations": gpa,
        "gpa_above_2_subgroup": subgroup,
        "calibration": calibration,
        "figures": [p.relative_to(ML_DIR).as_posix() for p in sorted(FIGURE_DIR.glob("*.png"))],
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_OUT.relative_to(ML_DIR.parent).as_posix()} and {len(report['figures'])} figures")


if __name__ == "__main__":
    main()
