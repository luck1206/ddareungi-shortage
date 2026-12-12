"""
실험 A/B/C × 모델 3개를 같은 조건으로 학습·채점한다.

  실험 A: 기본 변수 (달력, 대여소, 과거 이력)
  실험 B: A + 기상예보                    → 날씨 효과
  실험 C: B + 출근 수요 유지율             → 핵심 아이디어의 추가 효과 (retention 컬럼이 있을 때만)
  실험 D: C + 유지율×강수확률 상호작용      → 개선 없음 (트리가 이미 상호작용을 학습)
  실험 F: C + 과거 부족 비율 (요일별·전체)   → 최종 모델. 검증(2024) 점수로 판단
          (E는 팀원의 고정 통계 모델 extension_model/ 이 쓰는 이름이라 건너뜀)

  모델: 로지스틱 회귀, 랜덤 포레스트, LightGBM

분할과 채점 (베이스라인과 같음):
  2023 학습 → 2024 검증(F1 최대 임계값 선택) → 2025 평가(그 임계값 그대로)

실행 (저장소 루트에서):  python -m src.train
결과:
  outputs/tables/results.csv            실험·모델별 지표 (베이스라인 줄과 함께)
  data/processed/pred_test.parquet      2025 예측 점수 (우선순위표·오류 분석용)
  data/processed/models/*.joblib        학습한 모델 (SHAP용)
"""
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.evaluate import evaluate, pick_threshold  # noqa: E402
from src.baseline import save, VALID_START, TEST_START  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
MODEL_DIR = ROOT / config.PROCESSED / "models"

# ───────────────────────── 피처 묶음 ─────────────────────────
# 이름은 docs/leakage_check.md 와 같아야 한다. 18시 이후 정보는 절대 넣지 않는다.
FEAT_A = ["dow", "month", "is_weekend", "is_holiday", "docks",
          "rent_d1", "rent_d7", "y_d7", "stock17_d1"]
FEAT_B = FEAT_A + ["fcst_temp", "fcst_rain", "fcst_pop"]
FEAT_C = FEAT_B + ["retention"]
FEAT_D = FEAT_C + ["ret_x_pop", "drop_x_pop"]      # 유지율 × 강수확률 상호작용
FEAT_F = FEAT_C + ["short_rate_dow", "short_rate_all"]   # 과거 부족 비율 (D가 아니라 C에 추가)
EXPERIMENTS = {"A": FEAT_A, "B": FEAT_B, "C": FEAT_C, "D": FEAT_D, "F": FEAT_F}


def make_models():
    """불균형 데이터라 세 모델 모두 소수 클래스(부족)에 가중치를 준다.
    결측 채우기·스케일링은 파이프라인 안에 넣어 학습 데이터로만 fit 되게 한다."""
    return {
        "로지스틱": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(class_weight="balanced", max_iter=1000)),
        "랜덤포레스트": make_pipeline(SimpleImputer(strategy="median"),
                                RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                                       class_weight="balanced", n_jobs=-1,
                                                       random_state=config.SEED)),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                   is_unbalance=True, random_state=config.SEED, verbose=-1),
    }


def split(df):
    train = df[df["date"] < VALID_START]
    valid = df[(df["date"] >= VALID_START) & (df["date"] < TEST_START)]
    test = df[df["date"] >= TEST_START]
    return train, valid, test


def main():
    df = pd.read_parquet(ROOT / config.PROCESSED / "final_table.parquet")
    df["date"] = df["date"].astype(str)
    train, valid, test = split(df)
    print(f"학습 {len(train):,} / 검증 {len(valid):,} / 평가 {len(test):,}행")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    rows, preds = [], test[["station_id", "date", "y"]].copy()

    for exp, feats in EXPERIMENTS.items():
        missing = [c for c in feats if c not in df.columns]
        if missing:
            print(f"\n[실험 {exp}] 건너뜀 — 없는 컬럼: {missing}")
            continue
        print(f"\n[실험 {exp}] 피처 {len(feats)}개")

        for name, model in make_models().items():
            model.fit(train[feats], train["y"])
            v = valid.assign(score=model.predict_proba(valid[feats])[:, 1])
            t = test.assign(score=model.predict_proba(test[feats])[:, 1])

            th = pick_threshold(v)                       # 임계값은 2024에서만 정한다
            row = evaluate(t, f"{exp} {name}", threshold=th)
            row["실험"] = exp
            row["검증_PR-AUC"] = average_precision_score(v["y"], v["score"])   # 모델 선택은 이 값으로
            rows.append(row)
            preds[f"{exp}_{name}"] = t["score"].values
            joblib.dump({"model": model, "features": feats},
                        MODEL_DIR / f"{exp}_{name}.joblib")
            print(f"  {name:<8} 검증 PR-AUC {row['검증_PR-AUC']:.3f}  평가 PR-AUC {row['PR-AUC']:.3f}  F1 {row['F1']:.3f}  "
                  f"Top50 R {row['Top50_Recall']:.3f}  P {row['Top50_Precision']:.3f}  (임계값 {th})")

    save(rows)
    preds.to_parquet(ROOT / config.PROCESSED / "pred_test.parquet", index=False)

    res = pd.read_csv(ROOT / config.OUTPUTS / "tables" / "results.csv", encoding="utf-8-sig")
    cols = ["실험", "모델", "검증_PR-AUC", "PR-AUC", "F1", "Recall", "Precision", "Top50_Recall", "Top50_Precision"]
    print("\n전체 결과 (베이스라인 포함)")
    print(res[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
