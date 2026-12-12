"""Reproduce a 2025 evaluation day using the team's official F LightGBM.
No training, no live API, no D/E fallback. Load only a trusted team joblib.
Official reference: main @ 2e67521, src/train.py and outputs/tables/results.csv.
"""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "dow", "month", "is_weekend", "is_holiday", "docks",
    "rent_d1", "rent_d7", "y_d7", "stock17_d1",
    "fcst_temp", "fcst_rain", "fcst_pop", "retention",
    "short_rate_dow", "short_rate_all",
]
MODEL = "F_LightGBM"
NOTICE = "2025년 재현, 전날 18시 시점 가정"
REFERENCE = "2e67521ad08ed7a6a7abdbc3b6e8a9b19aa70075"
KEY = ["station_id", "date"]
THRESHOLD = 0.65


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_day(path, day, columns):
    df = pd.read_parquet(path, columns=columns)
    df["date"] = pd.to_datetime(df["date"], errors="raise").dt.strftime("%Y-%m-%d")
    df = df.loc[df["date"].eq(day)].copy()
    df["station_id"] = df["station_id"].astype("string").str.strip()
    if (df.empty or df[KEY].isna().any().any()
            or df["station_id"].eq("").any() or df.duplicated(KEY).any()):
        raise ValueError(f"Missing date, invalid or duplicate station keys: {path}")
    return df


def read_metrics(path):
    metrics = pd.read_csv(path, encoding="utf-8-sig")
    required = {"모델", "실험", "검증_PR-AUC", "PR-AUC", "F1",
                "Top50_Precision", "Top50_Recall", "임계값"}
    if not required.issubset(metrics.columns) or metrics["모델"].duplicated().any():
        raise ValueError("Invalid official results.csv")
    row = metrics.loc[metrics["모델"].eq("F LightGBM")]
    if len(row) != 1 or row.iloc[0]["임계값"] != THRESHOLD:
        raise ValueError("Expected official F threshold 0.65")
    if metrics.loc[metrics["검증_PR-AUC"].idxmax(), "모델"] != "F LightGBM":
        raise ValueError("F is not the selected validation model")
    # Pin this web revision to the official results published on 2026-12-13.
    expected = {"검증_PR-AUC": 0.4470972957351152,
                "PR-AUC": 0.4466355389284274,
                "F1": 0.4617343474127394,
                "Top50_Precision": 0.5381564245810055}
    for name, value in expected.items():
        if not np.isclose(row.iloc[0][name], value, atol=1e-10, rtol=0):
            raise ValueError(f"Official F result mismatch: {name}")
    return metrics


def load_model(path):
    if path.name != MODEL + ".joblib":
        raise ValueError("Only official F_LightGBM.joblib is accepted")
    saved = joblib.load(path)  # Only load trusted team-produced artifacts.
    model = saved["model"]
    if (not isinstance(model, lgb.LGBMClassifier)
            or list(saved["features"]) != FEATURES
            or list(model.feature_name_) != FEATURES
            or list(model.classes_) != [0, 1]):
        raise ValueError("F model feature order or classifier mismatch")
    params = model.get_params()
    expected = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
                "is_unbalance": True, "random_state": 42}
    if any(params.get(k) != v for k, v in expected.items()):
        raise ValueError("F model training settings mismatch")
    return model, params


def records(df):
    return json.loads(df.to_json(orient="records", force_ascii=False, double_precision=15))


def prepare(model_path, table_path, pred_path, results_path, day, output):
    date = pd.Timestamp(day)
    if date.strftime("%Y-%m-%d") != day or not "2025-01-01" <= day <= "2025-12-31":
        raise ValueError("Select a date in the held-out 2025 evaluation period")
    metrics = read_metrics(results_path)
    model, params = load_model(model_path)
    columns = KEY + ["y", "lat", "lon", "gu", "nx", "ny", "base_time"] + FEATURES
    d = read_day(table_path, day, columns)
    ref = read_day(pred_path, day, KEY + ["y", MODEL])
    if len(d) != len(ref) or not d["y"].isin([0, 1]).all():
        raise ValueError("Official evaluation row count or label mismatch")

    # Preserve the official LightGBM missing-value policy: NaN is a valid input.
    # Dropping incomplete rows would silently change the research cohort.
    x = d[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(x.to_numpy()).any():
        raise ValueError("Infinite feature values")
    for col in ["short_rate_dow", "short_rate_all", "y_d7", "is_holiday"]:
        if not x[col].dropna().between(0, 1).all():
            raise ValueError(f"Invalid rate/flag: {col}")
    if not x["fcst_pop"].dropna().between(0, 100).all():
        raise ValueError("Invalid POP")
    if not x["fcst_rain"].dropna().ge(0).all():
        raise ValueError("Invalid precipitation")
    if not d["base_time"].dropna().eq(1700).all():
        raise ValueError("Unexpected forecast issue hour")
    for key, value in {"dow": date.dayofweek, "month": date.month,
                       "is_weekend": int(date.dayofweek >= 5)}.items():
        if not x[key].eq(value).all():
            raise ValueError(f"Calendar mismatch: {key}")

    score = model.predict_proba(x)[:, 1]
    d["score"] = score
    # Reference scores and labels are used only after inference, for verification.
    merged = d[KEY + ["y", "score"]].merge(
        ref, on=KEY, how="outer", validate="one_to_one",
        suffixes=("", "_ref"), indicator=True)
    if (not merged["_merge"].eq("both").all()
            or not merged["y"].eq(merged["y_ref"]).all()
            or not np.isfinite(score).all()
            or not ((score >= 0) & (score <= 1)).all()
            or not np.allclose(merged["score"], merged[MODEL], rtol=0, atol=1e-10)):
        raise ValueError("Prediction/label mismatch with official pred_test.parquet")

    raw = model.booster_.predict(x, raw_score=True)
    contrib = model.booster_.predict(x, pred_contrib=True)
    if (contrib.shape != (len(d), len(FEATURES) + 1)
            or not np.isfinite(contrib).all()
            or not np.allclose(contrib.sum(axis=1), raw, rtol=1e-8, atol=1e-8)):
        raise ValueError("TreeSHAP additivity failed")
    d["prediction"] = (score >= THRESHOLD).astype(int)
    d["raw_score"] = raw
    d["explanation"] = [
        {"base": float(row[-1]), "features": dict(zip(FEATURES, map(float, row[:-1])))}
        for row in contrib
    ]
    # The official final table does not require station names. Do not invent names.
    d["station_name"] = "대여소 " + d["station_id"]
    d["gu"] = d["gu"].fillna("자치구 미확인")
    # Stable ties preserve the official input order (same policy as nlargest).
    d = d.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    top = d.head(50)
    validation = metrics.loc[metrics["검증_PR-AUC"].notna(), ["모델", "검증_PR-AUC"]]
    validation = validation.rename(columns={"검증_PR-AUC": "PR-AUC"})
    cols = KEY + ["station_name", "gu", "lat", "lon", "nx", "ny", "rank", "score",
                  "prediction", "raw_score", "y", "explanation"] + FEATURES
    payload = {
        "mode": "replay", "source": "공식 F 평가 데이터", "notice": NOTICE,
        "reference_commit": REFERENCE, "date": day,
        "cutoff_kst": str(date - pd.Timedelta(hours=6)),
        "model": MODEL, "threshold": THRESHOLD, "features": FEATURES,
        "scored_count": len(d), "top_count": len(top), "top_hits": int(top["y"].sum()),
        "actual_positives": int(d["y"].sum()), "reference_match": True,
        "max_score_difference": float(np.max(np.abs(merged["score"] - merged[MODEL]))),
        "missing_input_rows": int(x.isna().any(axis=1).sum()),
        "metrics": records(metrics), "validation_metrics": records(validation),
        "model_settings": params_subset(params),
        "artifact_sha256": {p.name: sha256(p) for p in (model_path, table_path, pred_path, results_path)},
        "stations": records(d[cols]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=output.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, allow_nan=False)
        os.replace(tmp, output)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"{day}: official F, {len(d)} stations, reference scores and TreeSHAP verified")
    return payload


def params_subset(params):
    return {k: params[k] for k in
            ("n_estimators", "learning_rate", "num_leaves", "is_unbalance", "random_state")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="2025-MM-DD")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "ddareungi/research.json")
    args = parser.parse_args()
    prepare(args.model, args.table, args.pred, args.results, args.date, args.output)


if __name__ == "__main__":
    main()
