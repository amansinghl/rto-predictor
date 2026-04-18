"""train lightgbm + isotonic calibrator, save one bundle.

    uv run python -m src.train
    uv run python -m src.train data/raw/shipments.parquet
"""
import sys
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    precision_recall_curve,
)
from .config import (
    BUNDLE, FEATURES, CATEGORICAL, SCHEMA_VERSION,
)
from .data import load
from .features import build_training, build_lookups


def split_by_month(df: pd.DataFrame):
    df = df.copy()
    df["_month"] = df["shipment_date"].dt.to_period("M")
    months = sorted(df["_month"].unique())
    assert len(months) >= 4, f"need ≥4 months of data, got {len(months)}"
    test_m = months[-2:]
    val_m = months[-4:-2]
    train_m = months[:-4]
    print(f"months: train={train_m[0]}..{train_m[-1]}  val={val_m[0]}..{val_m[-1]}  test={test_m[0]}..{test_m[-1]}")
    return (
        df[df["_month"].isin(train_m)].drop(columns="_month"),
        df[df["_month"].isin(val_m)].drop(columns="_month"),
        df[df["_month"].isin(test_m)].drop(columns="_month"),
    )


def to_xy(df: pd.DataFrame):
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X, df["label"].to_numpy()


def threshold_table(y, p, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)):
    rows = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({"threshold": t, "precision": round(prec, 3),
                     "recall": round(rec, 3), "f1": round(f1, 3),
                     "tp": tp, "fp": fp, "fn": fn})
    return rows


def best_f1(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    i = int(np.argmax(f1))
    return {"threshold": float(thr[min(i, len(thr) - 1)]),
            "precision": float(prec[i]), "recall": float(rec[i]),
            "f1": float(f1[i])}


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    df = load(src)
    print(f"loaded {len(df):,} rows, rto rate={df['label'].mean():.3%}")

    print("building features (rolling LOO rates)...")
    df = build_training(df)
    train_df, val_df, test_df = split_by_month(df)
    print(f"train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")

    X_tr, y_tr = to_xy(train_df)
    X_va, y_va = to_xy(val_df)
    X_te, y_te = to_xy(test_df)

    pos, neg = int(y_tr.sum()), int((y_tr == 0).sum())
    spw = neg / max(pos, 1)

    params = {
        "objective": "binary",
        "metric": ["binary_logloss", "average_precision"],
        "learning_rate": 0.05,
        "num_leaves": 127,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 5,
        "scale_pos_weight": spw,
        "verbose": -1,
    }
    dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=CATEGORICAL)
    dva = lgb.Dataset(X_va, y_va, categorical_feature=CATEGORICAL, reference=dtr)
    booster = lgb.train(
        params, dtr, num_boost_round=2000, valid_sets=[dva],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
    )

    p_va = booster.predict(X_va)
    p_te = booster.predict(X_te)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_va, y_va)
    p_te_cal = iso.predict(p_te)

    # lookups: use train+val (not test) so test metrics stay honest.
    train_val = pd.concat([train_df, val_df], ignore_index=True)
    lookups = build_lookups(train_val)
    for k, v in lookups.items():
        if isinstance(v, dict):
            print(f"  lookup {k}: {len(v):,} keys")

    metrics = {
        "roc_auc": float(roc_auc_score(y_te, p_te_cal)),
        "pr_auc": float(average_precision_score(y_te, p_te_cal)),
        "brier_raw": float(brier_score_loss(y_te, p_te)),
        "brier_cal": float(brier_score_loss(y_te, p_te_cal)),
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
        "pos_rate_test": float(y_te.mean()),
        "scale_pos_weight": float(spw),
        "best_iter": int(booster.best_iteration or 0),
        "best_f1": best_f1(y_te, p_te_cal),
        "threshold_table": threshold_table(y_te, p_te_cal),
    }
    print(json.dumps(metrics, indent=2, default=str))

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "booster": booster.model_to_string(),
        "calibrator": iso,
        "lookups": lookups,
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "pandas_categorical": booster.pandas_categorical or [],
        "metrics": metrics,
    }
    joblib.dump(bundle, BUNDLE)
    print(f"\nsaved {BUNDLE}")


if __name__ == "__main__":
    main()
