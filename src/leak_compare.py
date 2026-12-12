"""
누수 비교 실험 B' — 예보 대신 '당일 실제 관측 날씨'를 넣으면 성능이 얼마나 부풀려지나.

  B  (본 실험): A + 전날 17시 예보 (fcst_temp, fcst_rain, fcst_pop)
  B' (비교용): A + 당일 07~10시 실제 관측 (obs_temp, obs_rain, obs_wet)
  F  (최종)  : F와 같고 예보 대신 관측을 넣은 F'도 같이 비교

관측 날씨는 예측 시점(전날 18시)에 알 수 없으므로 B'·F'는 최종 모델에 쓰지 않는다.
"관측값을 쓰면 성능이 이만큼 좋아 보인다 → 그래서 예보만 썼다"는 증거용이다.

관측값: 서울 ASOS(108) 08·09·10시 값 (= 07~10시 동안의 값)
  obs_temp = 기온 평균, obs_rain = 강수량 합, obs_wet = 강수량 합 ≥ 1mm (config.RAIN_MM)
학습·검증·평가 분할, 모델, 임계값 선택은 src/train.py 와 같다 (LightGBM만).

실행 (저장소 루트):  python -m src.leak_compare
결과: outputs/tables/leak_compare.csv
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.evaluate import evaluate, pick_threshold  # noqa: E402
from src.train import FEAT_A, FEAT_B, FEAT_F, split  # noqa: E402

FCST = ["fcst_temp", "fcst_rain", "fcst_pop"]
OBS = ["obs_temp", "obs_rain", "obs_wet"]


def read_obs():
    """ASOS 시간 자료(.xls 이름의 탭 구분 텍스트) → 날짜별 07~10시 관측."""
    frames = []
    for f in sorted((ROOT / config.RAW / "asos").glob("*.xls")):
        a = pd.read_csv(f, sep="\t", encoding="cp949")
        a.columns = ["st", "name", "dt", "temp", "rain"]
        frames.append(a)
    a = pd.concat(frames)
    a["dt"] = pd.to_datetime(a["dt"])
    a["rain"] = a["rain"].fillna(0)                 # 빈칸 = 비 안 옴
    a = a[a["dt"].dt.hour.isin([8, 9, 10])]         # 08·09·10시 값 = 07~10시 동안
    a["date"] = a["dt"].dt.strftime("%Y-%m-%d")
    obs = a.groupby("date").agg(obs_temp=("temp", "mean"), obs_rain=("rain", "sum")).reset_index()
    obs["obs_wet"] = (obs["obs_rain"] >= config.RAIN_MM).astype(int)
    return obs


def main():
    df = pd.read_parquet(ROOT / config.PROCESSED / "final_table.parquet")
    df["date"] = df["date"].astype(str)
    df = df.merge(read_obs(), on="date", how="left")
    print(f"관측 결합 실패 {df['obs_temp'].isna().mean():.2%}")
    train, valid, test = split(df)

    no_fcst = [c for c in FEAT_F if c not in FCST]
    exps = {"B (예보)": FEAT_B, "B' (당일 관측)": FEAT_A + OBS,
            "F (예보)": FEAT_F, "F' (당일 관측)": no_fcst + OBS}
    rows = []
    for name, feats in exps.items():
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                           is_unbalance=True, random_state=config.SEED, verbose=-1)
        m.fit(train[feats], train["y"])
        v = valid.assign(score=m.predict_proba(valid[feats])[:, 1])
        t = test.assign(score=m.predict_proba(test[feats])[:, 1])
        row = evaluate(t, name, threshold=pick_threshold(v))
        row["검증_PR-AUC"] = average_precision_score(v["y"], v["score"])
        rows.append(row)
        print(f"{name:<14} 검증 PR-AUC {row['검증_PR-AUC']:.3f}  평가 PR-AUC {row['PR-AUC']:.3f}  "
              f"F1 {row['F1']:.3f}  Top50 P {row['Top50_Precision']:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / config.OUTPUTS / "tables" / "leak_compare.csv", index=False, encoding="utf-8-sig")
    print("저장: outputs/tables/leak_compare.csv")


if __name__ == "__main__":
    main()
