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
 10. 누수 없앤 F + 하이퍼파라미터 탐색 + 시간 순서 교차검증 (2023~2024 안에서만 고르고, 2025는 마지막에 한 번)
     - 전날 대여량 → 전전날 대여량, 유지율 → 전전날까지의 비 온 날로 계산한 값
     - 확장 창 3겹: 23상→23하, 23→24상, 23~24상→24하 / 탐색 때는 학습 행 50% 표본
 11. 단순 기준선: 전날 17시 재고만 / 재고 + 과거 부족 비율만 쓴 로지스틱 (2023 학습, 2025 평가)
 12. F에서 날씨 예보 3개를 뺀 모델과 비교 (+ 평가 날짜 부트스트랩 구간)
 13. 일별 분포: 358일 각각의 Top50 정밀도·PR-AUC에서 F가 B0보다 나은 날의 비율과 차이 분포
 14. F 안에서 LightGBM − 랜덤 포레스트, LightGBM − 로지스틱 차이의 날짜 부트스트랩 구간
 15. 검증(2024) Top50 정밀도로 F의 세 모델을 골랐을 때 선택이 바뀌는지
 16. 기준1(07시 상태와 관계없이 08~10시에 한 번이라도 2대 이하)로 F와 B0 예측을 다시 채점 (재학습 없음)
     B0는 기준2 이력과 기준1 이력 두 가지
 17. 재고 + 과거 부족 비율 3피처를 LightGBM으로 (11의 로지스틱과 비교해 피처·알고리즘 효과 분리)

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
from src.train import FEAT_C, FEAT_F, make_models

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


GRID = [dict(num_leaves=nl, learning_rate=lr, min_child_samples=mc)
        for nl in (15, 31, 63) for lr in (0.05, 0.1) for mc in (20, 100)]
OFFICIAL = dict(num_leaves=31, learning_rate=0.05, min_child_samples=20)


def clean_table(f):
    """18시 이후 정보를 뺀 피처: rent_d2(전전날 하루 대여량), retention_c(전전날까지 기준 유지율)."""
    k = ["station_id", "date"]
    prev = f[k + ["rent_d1"]].copy()
    prev["date"] = prev["date"] + pd.Timedelta(days=1)
    g = f.merge(prev.rename(columns={"rent_d1": "rent_d2"}), on=k, how="left")
    # 행 D-1의 유지율은 D-1보다 앞선 평일(= D-2까지)만 쓴다 → 목표일 D에는 '하루 전 행'의 값을 붙인다
    src = g[k + ["retention"]].rename(columns={"date": "key", "retention": "retention_c"}).sort_values("key")
    look = g[k].copy()
    look["key"] = look["date"] - pd.Timedelta(days=1)
    look = pd.merge_asof(look.sort_values("key"), src, on="key", by="station_id", direction="backward")
    g = g.merge(look[k + ["retention_c"]], on=k, how="left")
    feats = [{"rent_d1": "rent_d2", "retention": "retention_c"}.get(c, c) for c in FEAT_F]
    return g, feats


def lgbm(params, seed=config.SEED):
    return LGBMClassifier(n_estimators=300, is_unbalance=True, random_state=seed, verbose=-1, **params)


def clean_tuned(f, frac=0.5):
    g, feats = clean_table(f)
    d = g["date"]
    folds = [(d < "2023-07-01", (d >= "2023-07-01") & (d < "2024-01-01")),
             (d < "2024-01-01", (d >= "2024-01-01") & (d < "2024-07-01")),
             (d < "2024-07-01", (d >= "2024-07-01") & (d < "2025-01-01"))]
    rows = []
    for prm in GRID:
        sc = []
        for tr_m, va_m in folds:
            tr = g[tr_m].sample(frac=frac, random_state=config.SEED)
            va = g[va_m]
            m = lgbm(prm).fit(tr[feats], tr["y"])
            sc.append(ap(va["y"], m.predict_proba(va[feats])[:, 1]))
        rows.append({**prm, "겹1": sc[0], "겹2": sc[1], "겹3": sc[2], "평균": float(np.mean(sc)),
                     "공식 설정": prm == OFFICIAL})
        print(f"  {prm} → {np.mean(sc):.4f}", flush=True)
    cv = pd.DataFrame(rows).sort_values("평균", ascending=False)
    best = {k: cv.iloc[0][k] for k in ("num_leaves", "learning_rate", "min_child_samples")}
    best = {"num_leaves": int(best["num_leaves"]), "learning_rate": float(best["learning_rate"]),
            "min_child_samples": int(best["min_child_samples"])}
    print("  선택:", best, flush=True)

    # 2025 평가: 아래 네 모델은 탐색 전에 정해 둔 것이며, 2025는 여기서 한 번만 본다
    y23, y24, y25 = (g[d.dt.year == y] for y in (2023, 2024, 2025))
    y2324 = g[d.dt.year <= 2024]
    te = y25.copy()
    out = []
    for name, train, cols, prm in [("공식 F (누수 있음)", y23, FEAT_F, OFFICIAL),
                                   ("깨끗한 F, 공식 설정", y23, feats, OFFICIAL),
                                   ("깨끗한 F, 교차검증으로 고른 설정", y23, feats, best),
                                   ("깨끗한 F, 고른 설정, 2023~24 학습", y2324, feats, best)]:
        m = lgbm(prm).fit(train[cols], train["y"])
        te["p"] = m.predict_proba(te[cols])[:, 1]
        va = ap(y24["y"], m.predict_proba(y24[cols])[:, 1]) if train is y23 else np.nan
        out.append({"모델": name, "설정": str(prm), "검증 PR-AUC (2024)": va,
                    "평가 PR-AUC (2025)": ap(te["y"], te["p"]), "평가 Top50": top50_by_day(te, "p").mean()})
        print(f"  {name}: {out[-1]['평가 PR-AUC (2025)']:.4f}", flush=True)
    cv.to_csv(OUT / "extra_cv_grid.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(out)


def boot_diff(te, a, b, n=300, seed=config.SEED):
    """평가 날짜를 다시 뽑아 (PR-AUC 차이, Top50 차이)의 95% 구간."""
    dates = np.sort(te["date"].unique())
    idx = [np.where(te["date"].values == d)[0] for d in dates]
    y, sa, sb = te["y"].values, te[a].values, te[b].values
    ta, tb = top50_by_day(te, a).reindex(dates).values, top50_by_day(te, b).reindex(dates).values
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        k = rng.integers(0, len(dates), len(dates))
        ii = np.concatenate([idx[j] for j in k])
        v.append((ap(y[ii], sa[ii]) - ap(y[ii], sb[ii]), ta[k].mean() - tb[k].mean()))
    lo, hi = np.percentile(np.array(v), [2.5, 97.5], axis=0)
    return lo, hi


def simple_baseline(f, p):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr, va, te = (f[f["date"].dt.year == y] for y in (2023, 2024, 2025))
    te = te[["station_id", "date", "y"] + FEAT_F].copy()
    rows = []
    for name, feats in [("전날 17시 재고만 (로지스틱)", ["stock17_d1"]),
                        ("재고 + 과거 부족 비율 (로지스틱)", ["stock17_d1", "short_rate_dow", "short_rate_all"])]:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=1000)).fit(tr[feats], tr["y"])
        te["s"] = m.predict_proba(te[feats])[:, 1]
        rows.append({"모델": name, "피처 수": len(feats), "검증 PR-AUC": ap(va["y"], m.predict_proba(va[feats])[:, 1]),
                     "평가 PR-AUC": ap(te["y"], te["s"]), "평가 Top50": top50_by_day(te, "s").mean()})
        print(f"  {name}: {rows[-1]['평가 PR-AUC']:.4f}", flush=True)
    for name, col in [("B0 과거 부족 빈도", "B0"), ("F LightGBM (공식)", F)]:
        rows.append({"모델": name, "피처 수": 15 if col == F else 1, "평가 PR-AUC": ap(p["y"], p[col]),
                     "평가 Top50": top50_by_day(p, col).mean()})
    return pd.DataFrame(rows)


def no_forecast(f, n_boot=300):
    tr, va, te = (f[f["date"].dt.year == y] for y in (2023, 2024, 2025))
    te = te[["station_id", "date", "y"] + FEAT_F].copy()
    wo = [c for c in FEAT_F if not c.startswith("fcst_")]
    rows = []
    for name, feats, col in [("F (공식 피처 15개)", FEAT_F, "p_f"), ("F − 예보 (12개)", wo, "p_wo")]:
        m = fit_lgbm(tr, feats)
        te[col] = m.predict_proba(te[feats])[:, 1]
        rows.append({"모델": name, "검증 PR-AUC": ap(va["y"], m.predict_proba(va[feats])[:, 1]),
                     "평가 PR-AUC": ap(te["y"], te[col]), "평가 Top50": top50_by_day(te, col).mean()})
        print(f"  {name}: {rows[-1]['평가 PR-AUC']:.4f}", flush=True)
    lo, hi = boot_diff(te, "p_f", "p_wo", n_boot)
    rows.append({"모델": f"차이 (F − 예보 뺀 F) 95% 구간: PR-AUC [{lo[0]:.4f}, {hi[0]:.4f}], Top50 [{lo[1]:.4f}, {hi[1]:.4f}]"})
    return pd.DataFrame(rows)


def daily_dist(p):
    t_f, t_b = top50_by_day(p, F), top50_by_day(p, "B0")
    ap_day = p.groupby("date").apply(lambda g: pd.Series(
        {"F": ap(g["y"], g[F]), "B0": ap(g["y"], g["B0"])} if g["y"].sum() > 0 else {"F": np.nan, "B0": np.nan}))
    rows = []
    for name, d in [("Top50 정밀도", t_f - t_b), ("PR-AUC (그날만)", (ap_day["F"] - ap_day["B0"]).dropna())]:
        q = d.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        rows.append({"지표": name, "날수": len(d), "F가 나은 날": (d > 0).mean(), "같은 날": (d == 0).mean(),
                     "B0가 나은 날": (d < 0).mean(), "차이 평균": d.mean(), "10%": q[0.1], "25%": q[0.25],
                     "중앙값": q[0.5], "75%": q[0.75], "90%": q[0.9], "최소": d.min(), "최대": d.max()})
    day = pd.DataFrame({"F_Top50": t_f, "B0_Top50": t_b, "F_PR-AUC": ap_day["F"], "B0_PR-AUC": ap_day["B0"]})
    day.to_csv(OUT / "extra_daily_by_date.csv", encoding="utf-8-sig")
    return pd.DataFrame(rows)


def model_ci(p, n=300):
    rows = []
    for a, b in [(F, "F_랜덤포레스트"), (F, "F_로지스틱")]:
        lo, hi = boot_diff(p, a, b, n)
        rows.append({"비교": f"{a} − {b}", "PR-AUC 차이": ap(p["y"], p[a]) - ap(p["y"], p[b]),
                     "PR-AUC 하한": lo[0], "PR-AUC 상한": hi[0],
                     "Top50 차이": top50_by_day(p, a).mean() - top50_by_day(p, b).mean(),
                     "Top50 하한": lo[1], "Top50 상한": hi[1], "반복": n})
    return pd.DataFrame(rows)


def select_by_top50(f, p):
    tr, va = f[f["date"].dt.year == 2023], f[f["date"].dt.year == 2024]
    va = va[["station_id", "date", "y"] + FEAT_F].copy()
    rows = []
    for name, m in make_models().items():
        m.fit(tr[FEAT_F], tr["y"])
        va["s"] = m.predict_proba(va[FEAT_F])[:, 1]
        rows.append({"모델": f"F {name}", "검증 PR-AUC": ap(va["y"], va["s"]), "검증 Top50": top50_by_day(va, "s").mean(),
                     "평가 PR-AUC": ap(p["y"], p[f"F_{name}"]), "평가 Top50": top50_by_day(p, f"F_{name}").mean()})
        print(f"  {name}: 검증 Top50 {rows[-1]['검증 Top50']:.4f}", flush=True)
    return pd.DataFrame(rows)


def base1_score(f, p):
    t = pd.read_parquet(INTERIM / "target.parquet", columns=["station_id", "date", "y_base1"])
    t["date"] = pd.to_datetime(t["date"])
    # 기준1 이력으로 만든 B0: 대여소별 어제까지의 기준1 부족 비율 (B0와 같은 방식)
    s = f[["station_id", "date"]].merge(t, on=["station_id", "date"], how="left").sort_values("date")
    s["B0_base1"] = s.groupby("station_id")["y_base1"].transform(lambda x: x.shift(1).expanding().mean())
    d = p.merge(s, on=["station_id", "date"], how="left").dropna(subset=["y_base1"])
    d["B0_base1"] = d["B0_base1"].fillna(0)
    rows = []
    for lab, ycol in [("기준2 (공식 정답)", "y"), ("기준1 (이미 빈 곳 포함)", "y_base1")]:
        g = d.assign(y=d[ycol])
        for name, col in [("F LightGBM", F), ("B0 (기준2 이력)", "B0"), ("B0 (기준1 이력)", "B0_base1")]:
            rows.append({"정답": lab, "모델": name, "부족 비율": g["y"].mean(),
                         "PR-AUC": ap(g["y"], g[col]), "Top50 정밀도": top50_by_day(g, col).mean()})
    return pd.DataFrame(rows)


def three_feat_lgbm(f):
    tr, va, te = (f[f["date"].dt.year == y] for y in (2023, 2024, 2025))
    feats = ["stock17_d1", "short_rate_dow", "short_rate_all"]
    m = fit_lgbm(tr, feats)
    te = te[["station_id", "date", "y"] + feats].copy()
    te["s"] = m.predict_proba(te[feats])[:, 1]
    return pd.DataFrame([{"모델": "재고 + 과거 부족 비율 (LightGBM)", "피처 수": 3,
                          "검증 PR-AUC": ap(va["y"], m.predict_proba(va[feats])[:, 1]),
                          "평가 PR-AUC": ap(te["y"], te["s"]), "평가 Top50": top50_by_day(te, "s").mean()}])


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
            ("extra_missing_dates", lambda: missing_dates(f)),
            ("extra_daily_dist", lambda: daily_dist(p)),
            ("extra_model_ci", lambda: model_ci(p, args.n_boot)),
            ("extra_base1_score", lambda: base1_score(f, p))]
    if not args.no_lag:
        jobs.append(("extra_lag_test", lambda: lag_experiment(f)))
        jobs.append(("extra_rent_leak", lambda: rent_leak(f)))
        jobs.append(("extra_no_retention", lambda: no_retention(f)))
        jobs.append(("extra_clean_tuned", lambda: clean_tuned(f)))
        jobs.append(("extra_simple_baseline", lambda: simple_baseline(f, p)))
        jobs.append(("extra_no_forecast", lambda: no_forecast(f, args.n_boot)))
        jobs.append(("extra_select_top50", lambda: select_by_top50(f, p)))
        jobs.append(("extra_three_feat_lgbm", lambda: three_feat_lgbm(f)))
    if args.only:
        jobs = [j for j in jobs if any(k in j[0] for k in args.only)]
    for name, job in jobs:
        print(f"[{name}]")
        df = job()
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(df.round(4).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
