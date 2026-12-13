"""보고서 보충 분석 (공식 결과표 results.csv와 별도).

공식 학습(train.py)이 만든 예측표와 최종 표를 읽어 다음을 계산한다.
  1. 평일 / 주말·공휴일 분할 성능 (F LightGBM)
  2. 07시에 이미 2대 이하인 행을 뺀 성능 (F, B0)
  3. 출근 수요 유지율 3분위 × 비 예보(강수확률 60% 이상) 부족 비율 (2024~2025 평일)
  4. 날짜 단위 부트스트랩 95% 구간 (F−B0, C−B, B−A)
  5. 정답 지연 실험: 과거 부족 비율을 D-1 / D-7 / D-30까지의 정답으로 만들었을 때 검증 PR-AUC
     (2023 학습 40만 행 표본, 2024 검증, LightGBM 공식 설정)
  6. 전날 대여량 누수 점검: rent_d1(전날 하루 전체, 18시 이후 포함)을 D-2로 바꾸거나 뺐을 때
     F LightGBM의 2025 평가 성능 (2023 전체 학습, 공식 설정)
  7. F에서 유지율만 뺀 모델과 비교 (검증·평가 성능 + 평가 날짜 부트스트랩 구간)
  8. 오류 분석: F 평가 예측을 자치구별·월별로 나눈 성능
  9. 연도별 빠진 날짜 (최종 표 기준)

실행: python -m src.extra_analysis            (전부, 지연 실험 포함 수 분)
      python -m src.extra_analysis --no-lag   (지연 실험 생략)
      python -m src.extra_analysis --only bootstrap lag
결과: outputs/tables/extra_*.csv
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score as ap

import config
from src.train import FEAT_C, FEAT_F

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "outputs" / "tables"
F, C, B, A = "F_LightGBM", "C_LightGBM", "B_LightGBM", "A_LightGBM"


def top50_by_day(d, col):
    """날짜별 위험 상위 50곳의 실제 부족 비율 (날짜 순 Series)."""
    return d.sort_values(col, ascending=False).groupby("date").head(50).groupby("date")["y"].mean()


def load():
    f = pd.read_parquet(PROC / "final_table.parquet")
    f["date"] = pd.to_datetime(f["date"])
    p = pd.read_parquet(PROC / "pred_test.parquet")
    p["date"] = pd.to_datetime(p["date"])
    # 기준선 B0: 대여소별 어제까지의 부족 비율 (baseline.py와 같은 정의, 없으면 0)
    s = f.sort_values("date")[["station_id", "date", "y"]].copy()
    s["B0"] = s.groupby("station_id")["y"].transform(lambda x: x.shift(1).expanding().mean())
    p = p.merge(s[["station_id", "date", "B0"]], on=["station_id", "date"], how="left")
    p["B0"] = p["B0"].fillna(0)
    t = pd.read_parquet(INTERIM / "target.parquet", columns=["station_id", "date", "stock07"])
    t["date"] = pd.to_datetime(t["date"])
    p = p.merge(t, on=["station_id", "date"], how="left")
    p = p.merge(f[["station_id", "date", "is_weekend", "is_holiday"]], on=["station_id", "date"], how="left")
    return f, p


def split_weekday(p):
    rows = []
    wk = (p["is_weekend"] == 0) & (p["is_holiday"] == 0)
    for name, d in [("평일", p[wk]), ("주말·공휴일", p[~wk]), ("전체", p)]:
        rows.append({"구분": name, "날수": d["date"].nunique(), "부족비율": d["y"].mean(),
                     "F_PR-AUC": ap(d["y"], d[F]), "F_Top50": top50_by_day(d, F).mean()})
    return pd.DataFrame(rows)


def filter_stock07(p):
    rows = []
    for name, d in [("전체", p), ("07시 3대 이상만", p[p["stock07"] >= 3])]:
        rows.append({"평가 대상": name, "행 비율": len(d) / len(p),
                     "F_PR-AUC": ap(d["y"], d[F]), "F_Top50": top50_by_day(d, F).mean(),
                     "B0_PR-AUC": ap(d["y"], d["B0"]), "B0_Top50": top50_by_day(d, "B0").mean()})
    return pd.DataFrame(rows)


def tertile(f):
    w = f[(f["date"].dt.year >= 2024) & (f["is_weekend"] == 0) & (f["is_holiday"] == 0)]
    w = w.dropna(subset=["retention", "fcst_pop"]).copy()
    w["유지율 3분위"] = pd.qcut(w["retention"], 3, labels=["하위", "중간", "상위"])
    w["비 예보"] = w["fcst_pop"] >= 60
    g = w.groupby(["유지율 3분위", "비 예보"], observed=True)["y"].mean().unstack()
    g.columns = ["비 예보 없음", "비 예보 있음"]
    g["비율"] = g["비 예보 있음"] / g["비 예보 없음"]
    g["감소율"] = 1 - g["비율"]
    day = w.groupby("date")["fcst_pop"].median()
    rainy = day[day >= 60]
    print(f"  비 예보일(격자 중앙값 강수확률 60% 이상): {len(rainy)}일, 그중 7~9월 "
          f"{rainy.index.month.isin([7, 8, 9]).sum()}일")
    return g.reset_index()


def bootstrap(p, n=300, seed=config.SEED):
    dates = np.sort(p["date"].unique())
    idx = [np.where(p["date"].values == d)[0] for d in dates]
    y = p["y"].values
    cols = [F, "B0", C, B, A]
    score = {c: p[c].values for c in cols}
    day_top = {c: top50_by_day(p, c).reindex(dates).values for c in cols}
    pairs = [(F, "B0", "F − B0"), (C, B, "C − B (유지율)"), (B, A, "B − A (예보)")]
    rng = np.random.default_rng(seed)
    res = {lab: [] for *_, lab in pairs}
    for _ in range(n):
        k = rng.integers(0, len(dates), len(dates))
        ii = np.concatenate([idx[j] for j in k])
        yy = y[ii]
        for a, b, lab in pairs:
            res[lab].append((ap(yy, score[a][ii]) - ap(yy, score[b][ii]),
                             day_top[a][k].mean() - day_top[b][k].mean()))
    rows = []
    for lab, v in res.items():
        v = np.array(v)
        lo, hi = np.percentile(v, [2.5, 97.5], axis=0)
        rows.append({"비교": lab, "PR-AUC 차이 하한": lo[0], "PR-AUC 차이 상한": hi[0],
                     "Top50 차이 하한": lo[1], "Top50 차이 상한": hi[1], "반복": n})
    return pd.DataFrame(rows)


def lagged_rate(f, keys, lag):
    """목표일 D에 'D-lag일까지'의 정답만으로 만든 과거 부족 비율 (2일 미만이면 결측)."""
    s = f.sort_values("date")[keys + ["date", "y"]].copy()
    g = s.groupby(keys)
    s["cy"], s["cn"] = g["y"].cumsum(), g.cumcount() + 1
    look = f[list(dict.fromkeys(keys + ["station_id", "date"]))].copy()
    look["key_date"] = look["date"] - pd.Timedelta(days=lag)
    out = pd.merge_asof(look.sort_values("key_date"), s[keys + ["date", "cy", "cn"]]
                        .rename(columns={"date": "key_date"}).sort_values("key_date"),
                        on="key_date", by=keys, direction="backward")
    out["rate"] = (out["cy"] / out["cn"]).where(out["cn"] >= 2)
    return out.set_index(["station_id", "date"])["rate"]


def lag_experiment(f, n_sample=400_000):
    tr_all = f[f["date"].dt.year == 2023]
    va = f[f["date"].dt.year == 2024]
    tr = tr_all.sample(n=min(n_sample, len(tr_all)), random_state=config.SEED)

    def fit_score(train, valid, feats):
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                           is_unbalance=True, random_state=config.SEED, verbose=-1)
        m.fit(train[feats], train["y"])
        return ap(valid["y"], m.predict_proba(valid[feats])[:, 1])

    rows = [{"과거 부족 비율에 쓴 정답": "없음 (C)", "검증 PR-AUC": fit_score(tr, va, FEAT_C)}]
    for lag in (1, 7, 30):
        g = f.copy()
        g["short_rate_all"] = lagged_rate(g, ["station_id"], lag).reindex(
            pd.MultiIndex.from_frame(g[["station_id", "date"]])).values
        g["short_rate_dow"] = lagged_rate(g, ["station_id", "dow"], lag).reindex(
            pd.MultiIndex.from_frame(g[["station_id", "date"]])).values
        rows.append({"과거 부족 비율에 쓴 정답": f"D-{lag}까지",
                     "검증 PR-AUC": fit_score(g.loc[tr.index], g[g["date"].dt.year == 2024], FEAT_F)})
        print(f"  D-{lag}: {rows[-1]['검증 PR-AUC']:.4f}")
    return pd.DataFrame(rows)


def rent_leak(f):
    prev = f[["station_id", "date", "rent_d1"]].copy()
    prev["date"] = prev["date"] + pd.Timedelta(days=1)
    g = f.merge(prev.rename(columns={"rent_d1": "rent_d2"}), on=["station_id", "date"], how="left")
    tr, te = g[g["date"].dt.year == 2023], g[g["date"].dt.year == 2025]
    rows = []
    for name, feats in [("현재 F (전날 하루 대여량)", FEAT_F),
                        ("전전날(D-2) 대여량으로 교체", [c if c != "rent_d1" else "rent_d2" for c in FEAT_F]),
                        ("전날 대여량 제거", [c for c in FEAT_F if c != "rent_d1"])]:
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                           is_unbalance=True, random_state=config.SEED, verbose=-1)
        m.fit(tr[feats], tr["y"])
        s = te.assign(p=m.predict_proba(te[feats])[:, 1])
        rows.append({"조건": name, "평가 PR-AUC": ap(s["y"], s["p"]), "Top50 정밀도": top50_by_day(s, "p").mean()})
        print(f"  {name}: {rows[-1]['평가 PR-AUC']:.4f}")
    return pd.DataFrame(rows)


def fit_lgbm(train, feats):
    m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                       is_unbalance=True, random_state=config.SEED, verbose=-1)
    return m.fit(train[feats], train["y"])


def no_retention(f, n_boot=200, seed=config.SEED):
    tr, va, te = (f[f["date"].dt.year == y] for y in (2023, 2024, 2025))
    feats_wo = [c for c in FEAT_F if c != "retention"]
    te = te.copy()
    rows = []
    for name, feats, col in [("F (공식 피처 15개)", FEAT_F, "p_f"), ("F − 유지율 (14개)", feats_wo, "p_wo")]:
        m = fit_lgbm(tr, feats)
        te[col] = m.predict_proba(te[feats])[:, 1]
        rows.append({"모델": name, "검증 PR-AUC": ap(va["y"], m.predict_proba(va[feats])[:, 1]),
                     "평가 PR-AUC": ap(te["y"], te[col]), "평가 Top50": top50_by_day(te, col).mean()})
    dates = np.sort(te["date"].unique())
    idx = [np.where(te["date"].values == d)[0] for d in dates]
    y, a, b = te["y"].values, te["p_f"].values, te["p_wo"].values
    rng = np.random.default_rng(seed)
    diff = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[j] for j in rng.integers(0, len(dates), len(dates))])
        diff.append(ap(y[ii], a[ii]) - ap(y[ii], b[ii]))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    rows.append({"모델": f"차이 (F − 유지율 뺀 F) 평가 PR-AUC 95% 구간 [{lo:.4f}, {hi:.4f}]"})
    return pd.DataFrame(rows)


def error_analysis(f, p):
    d = p.merge(f[["station_id", "date", "gu"]], on=["station_id", "date"], how="left")
    d["월"] = d["date"].dt.month
    rows = []
    for by in ["gu", "월"]:
        for k, g in d.groupby(by):
            if g["y"].sum() == 0:
                continue
            rows.append({"구분": "자치구" if by == "gu" else "월", "값": k, "행 수": len(g),
                         "부족 비율": g["y"].mean(), "F PR-AUC": ap(g["y"], g[F]),
                         "B0 PR-AUC": ap(g["y"], g["B0"])})
    return pd.DataFrame(rows)


def missing_dates(f):
    have = set(f["date"].dt.normalize().unique())
    rows = []
    for y in (2023, 2024, 2025):
        days = pd.date_range(f"{y}-01-01", f"{y}-12-31")
        miss = [d for d in days if d not in have]
        rows.append({"연도": y, "있는 날": len(days) - len(miss), "빠진 날": len(miss),
                     "빠진 날짜": ", ".join(d.strftime("%m/%d") for d in miss)})
    return pd.DataFrame(rows)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--no-lag", action="store_true")
    ap_.add_argument("--n-boot", type=int, default=300)
    ap_.add_argument("--only", nargs="*", help="실행할 결과 이름 일부 (예: bootstrap lag)")
    args = ap_.parse_args()
    f, p = load()
    jobs = [("extra_weekday_split", lambda: split_weekday(p)),
            ("extra_stock07_filter", lambda: filter_stock07(p)),
            ("extra_retention_tertile", lambda: tertile(f)),
            ("extra_bootstrap_ci", lambda: bootstrap(p, args.n_boot)),
            ("extra_error_by_group", lambda: error_analysis(f, p)),
            ("extra_missing_dates", lambda: missing_dates(f))]
    if not args.no_lag:
        jobs.append(("extra_lag_test", lambda: lag_experiment(f)))
        jobs.append(("extra_rent_leak", lambda: rent_leak(f)))
        jobs.append(("extra_no_retention", lambda: no_retention(f)))
    if args.only:
        jobs = [j for j in jobs if any(k in j[0] for k in args.only)]
    for name, job in jobs:
        print(f"[{name}]")
        df = job()
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(df.round(4).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
