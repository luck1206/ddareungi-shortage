"""
SHAP 분석: 최종 모델이 '왜 위험하다고 판단했는지'를 설명한다.

  ① 전체 중요도: 어떤 변수가 예측에 가장 크게 기여했나 (평균 |SHAP|)
  ② 방향: 값이 클 때 위험을 올리나 내리나 (beeswarm 그림)
  ③ 우선순위표: 특정 날짜의 위험 상위 K곳 + 대여소별 위험을 올린 이유 3개

주의: SHAP 값은 '모델이 그렇게 판단한 근거'이지, 그 변수가 실제로 부족을 일으켰다는
인과적 증거가 아니다. (보고서 한계에 적기)

실행 (저장소 루트에서, train.py 를 먼저 돌린 뒤):
  python -m src.shap_analysis                  # 기본: 가장 큰 실험의 LightGBM
  python -m src.shap_analysis B_LightGBM 2025-06-10

결과:
  outputs/figures/shap_bar_<모델>.png, shap_beeswarm_<모델>.png
  outputs/tables/shap_importance_<모델>.csv
  outputs/tables/priority_<모델>_<날짜>.csv
"""
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.baseline import TEST_START  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"     # 한글 깨짐 방지 (Windows)
plt.rcParams["axes.unicode_minus"] = False

MODEL_DIR = ROOT / config.PROCESSED / "models"
FIG = ROOT / config.OUTPUTS / "figures"
TABLES = ROOT / config.OUTPUTS / "tables"
N_SAMPLE = 5000     # 그림용 표본 수 (전부 쓰면 느림)
TOP_K = 50          # 우선순위표에 넣을 대여소 수

# 그림·표에 쓸 한글 이름
LABEL = {
    "dow": "요일", "month": "월", "is_weekend": "주말", "is_holiday": "공휴일",
    "docks": "거치대 수", "rent_d1": "전날 하루 대여량", "rent_d7": "7일 전 하루 대여량",
    "y_d7": "7일 전 부족", "stock17_d1": "전날 17시 재고",
    "fcst_temp": "예보 기온", "fcst_rain": "예보 강수량", "fcst_pop": "예보 강수확률",
    "retention": "출근 수요 유지율",
    "ret_x_pop": "유지율×강수확률", "drop_x_pop": "(1-유지율)×강수확률",
    "short_rate_dow": "요일별 과거 부족률", "short_rate_all": "과거 부족률",
}


def pick_model(name=None):
    """이름을 안 주면 F → C → B → A 순서로 있는 LightGBM을 고른다 (D는 개선 없어 제외)."""
    if name:
        return name
    for exp in ("F", "C", "B", "A"):
        if (MODEL_DIR / f"{exp}_LightGBM.joblib").exists():
            return f"{exp}_LightGBM"
    sys.exit("모델 파일이 없습니다. 먼저 python -m src.train 을 실행하세요.")


def shap_values(model, X):
    """LightGBM은 TreeExplainer로 빠르게 계산한다. 버전에 따라 결과 모양이 달라서 맞춰 준다."""
    sv = shap.TreeExplainer(model).shap_values(X)
    if isinstance(sv, list):          # [0 클래스, 1 클래스]
        sv = sv[1]
    if sv.ndim == 3:                  # (행, 변수, 클래스)
        sv = sv[:, :, 1]
    return sv


def main():
    name = pick_model(sys.argv[1] if len(sys.argv) > 1 else None)
    saved = joblib.load(MODEL_DIR / f"{name}.joblib")
    model, feats = saved["model"], saved["features"]
    if "LightGBM" not in name:
        sys.exit("이 코드는 LightGBM(트리 모델)용입니다. 예: python -m src.shap_analysis B_LightGBM")

    df = pd.read_parquet(ROOT / config.PROCESSED / "final_table.parquet")
    df["date"] = df["date"].astype(str)
    test = df[df["date"] >= TEST_START].reset_index(drop=True)   # 설명도 평가 기간(2025)으로
    names = [LABEL.get(f, f) for f in feats]
    FIG.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    # ① ② 전체 중요도와 방향 (표본으로)
    sample = test.sample(min(N_SAMPLE, len(test)), random_state=config.SEED)
    X = sample[feats]
    sv = shap_values(model, X)

    imp = (pd.DataFrame({"변수": feats, "이름": names, "평균|SHAP|": np.abs(sv).mean(axis=0)})
             .sort_values("평균|SHAP|", ascending=False))
    imp["비중"] = imp["평균|SHAP|"] / imp["평균|SHAP|"].sum()
    imp.to_csv(TABLES / f"shap_importance_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"[{name}] 변수 중요도 (평가 기간 표본 {len(X):,}행)")
    print(imp[["이름", "평균|SHAP|", "비중"]].round(4).to_string(index=False))

    Xn = X.set_axis(names, axis=1)
    shap.summary_plot(sv, Xn, plot_type="bar", show=False)
    plt.title(f"변수 중요도 (평균 |SHAP|) — {name}")
    plt.tight_layout(); plt.savefig(FIG / f"shap_bar_{name}.png", dpi=150); plt.close()

    shap.summary_plot(sv, Xn, show=False)
    plt.title(f"변수 값에 따른 영향 방향 — {name}")
    plt.tight_layout(); plt.savefig(FIG / f"shap_beeswarm_{name}.png", dpi=150); plt.close()

    # ③ 우선순위표: 하루를 골라 위험 상위 K곳과 이유
    day = sys.argv[2] if len(sys.argv) > 2 else test["date"].max()
    d = test[test["date"] == day].copy()
    if d.empty:
        sys.exit(f"{day} 데이터가 없습니다.")
    d["위험확률"] = model.predict_proba(d[feats])[:, 1]
    d = d.nlargest(min(TOP_K, len(d)), "위험확률").reset_index(drop=True)
    sv_d = shap_values(model, d[feats])

    reasons = []
    for i in range(len(d)):
        order = np.argsort(-sv_d[i])[:3]                 # 위험을 가장 많이 올린 변수 3개
        reasons.append(", ".join(
            f"{names[j]}={d.loc[i, feats[j]]:g} ({sv_d[i, j]:+.2f})" for j in order if sv_d[i, j] > 0))
    pri = pd.DataFrame({"순위": range(1, len(d) + 1), "대여소": d["station_id"],
                        "위험확률": d["위험확률"].round(3), "주요 이유": reasons, "실제 부족": d["y"]})
    out = TABLES / f"priority_{name}_{day}.csv"
    pri.to_csv(out, index=False, encoding="utf-8-sig")
    hit = pri["실제 부족"].sum()
    print(f"\n{day} 우선순위 상위 {len(pri)}곳 중 실제 부족 {hit}곳 ({hit / len(pri):.0%})")
    print(pri.head(10).to_string(index=False))
    print(f"\n저장: outputs/figures/shap_*_{name}.png, {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
