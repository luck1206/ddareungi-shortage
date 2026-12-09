"""
출근 수요 유지율(retention) 만들기 — 실험 C의 핵심 피처.

  유지율 = 비 온 평일의 출근 대여 평균 ÷ 비 안 온 평일의 출근 대여 평균   (대여소별)
  → 1에 가까우면 비가 와도 사람들이 탄다 (비 오는 날에도 부족 위험 유지)
  → 0에 가까우면 비가 오면 안 탄다

규칙 (누수 방지):
  목표일 D의 유지율에는 D-1일까지의 과거만 쓴다.
  D-1일의 07~10시 비(ASOS 관측)와 대여 수는 D-1일 18시에 이미 알 수 있다.

계산:
  1. 출근 대여: lag_features 의 rent_d1(= D-1일 07~10시 대여)을 날짜를 하루 당겨 '그날 대여'로 바꾼다
  2. 비 온 날: 서울 ASOS(108) 08·09·10시 값(= 07~10시 동안 내린 비) 합 ≥ RAIN_MM
  3. 평일만 (주말·공휴일 제외), 대여소별로 비 온 날/안 온 날 대여 합과 일수를 누적
  4. 원래 유지율 = (비 온 날 평균) ÷ (안 온 날 평균)
  5. 수축: (n × 원래 + K × 전체 평균) ÷ (n + K),  n = 비 온 날 수, 전체 평균도 D-1까지
  6. 목표일 D에는 'D보다 앞선 마지막 평일'까지의 누적값을 붙인다 (merge_asof)

실행 (저장소 루트에서, prepare_team_files.py 를 먼저 돌린 뒤):
  python -m src.make_retention
입력: data/raw/asos/*.xls (기상자료개방포털 시간자료, 실제로는 탭 구분 텍스트),
      data/interim/lag_features.parquet, holidays.parquet, target.parquet
결과: data/interim/retention.parquet  (station_id, date, retention, rain_days)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

INTERIM = ROOT / config.INTERIM
ASOS_DIR = ROOT / config.RAW / "asos"


def read_rain():
    """ASOS 시간자료 → 날짜별 07~10시 강수 합과 비 온 날 여부."""
    files = sorted(ASOS_DIR.glob("*.xls")) + sorted(ASOS_DIR.glob("*.csv"))
    if not files:
        sys.exit(f"ASOS 파일 없음: {ASOS_DIR}")
    a = pd.concat([pd.read_csv(f, sep=None, engine="python", encoding="cp949", index_col=False)
                   for f in files], ignore_index=True)
    a["t"] = pd.to_datetime(a["일시"])
    a["mm"] = a["강수량(mm)"].fillna(0)            # 빈칸 = 비 안 옴
    # 'HH:00' 값은 직전 1시간 강수 → 08·09·10시 값이 07~10시에 내린 비
    am = a[a["t"].dt.hour.isin([8, 9, 10])]
    rain = am.groupby(am["t"].dt.strftime("%Y-%m-%d"))["mm"].sum().rename("rain_mm").reset_index()
    rain = rain.rename(columns={"t": "date"})
    rain["rain"] = (rain["rain_mm"] >= config.RAIN_MM).astype(int)
    return rain


def main():
    rain = read_rain()
    print(f"ASOS {rain['date'].min()} ~ {rain['date'].max()}, {len(rain)}일 중 "
          f"07~10시 {config.RAIN_MM}mm 이상 비 온 날 {rain['rain'].sum()}일")

    # 1. 그날의 출근 대여: D일의 rent_d1 = D-1일 대여  →  날짜를 하루 당긴다
    lag = pd.read_parquet(INTERIM / "lag_features.parquet", columns=["station_id", "date", "rent_d1"])
    r = lag.dropna(subset=["rent_d1"]).rename(columns={"rent_d1": "rent"})
    r["date"] = (pd.to_datetime(r["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")

    # 2~3. 비 여부 붙이고 평일만
    hol = pd.read_parquet(INTERIM / "holidays.parquet")
    hol_days = set(pd.to_datetime(hol.loc[hol["is_holiday"] == 1, "date"]).dt.strftime("%Y-%m-%d"))
    r = r.merge(rain[["date", "rain"]], on="date", how="inner")      # 관측 없는 날은 뺀다
    d = pd.to_datetime(r["date"])
    r = r[(d.dt.dayofweek < 5) & ~r["date"].isin(hol_days)].copy()
    r["date"] = pd.to_datetime(r["date"])
    r = r.sort_values(["station_id", "date"]).reset_index(drop=True)
    print(f"평일 출근 대여 기록 {len(r):,}행 (비 온 날 {r['rain'].mean():.1%})")

    # 누적 (그날까지 포함). 목표일에 붙일 때 '목표일보다 앞선 날'만 쓰므로 누수 없음
    g = r.groupby("station_id")
    r["rain_sum"] = (r["rent"] * r["rain"]).groupby(r["station_id"]).cumsum()
    r["rain_n"] = g["rain"].cumsum()
    r["dry_sum"] = (r["rent"] * (1 - r["rain"])).groupby(r["station_id"]).cumsum()
    r["dry_n"] = (1 - r["rain"]).groupby(r["station_id"]).cumsum()

    # 4. 원래 유지율 (맑은 날 평균이 0이거나 날 수가 너무 적으면 결측)
    dry_mean = (r["dry_sum"] / r["dry_n"]).where(r["dry_n"] >= config.MIN_DAYS)
    rain_mean = (r["rain_sum"] / r["rain_n"]).where(r["rain_n"] >= 1)
    r["raw"] = (rain_mean / dry_mean).replace([np.inf, -np.inf], np.nan)

    # 5. 전체 평균 유지율 (모든 대여소, 그날까지 누적) — 수축의 기준점
    day = r.groupby("date").agg(rain=("rain", "first"), s=("rent", "sum"), n=("rent", "size"))
    day["rs"], day["rn"] = (day["s"] * day["rain"]).cumsum(), (day["n"] * day["rain"]).cumsum()
    day["ds"], day["dn"] = (day["s"] * (1 - day["rain"])).cumsum(), (day["n"] * (1 - day["rain"])).cumsum()
    day["global"] = (day["rs"] / day["rn"]) / (day["ds"] / day["dn"])
    r = r.merge(day[["global"]], left_on="date", right_index=True, how="left")

    n, k = r["rain_n"], config.SHRINK_K
    r["retention"] = ((n * r["raw"].fillna(0) + k * r["global"]) / (n + k)).where(r["raw"].notna(), r["global"])

    # 6. 목표일 D에 'D보다 앞선 마지막 평일'까지의 값을 붙인다
    tg = pd.read_parquet(INTERIM / "target.parquet", columns=["station_id", "date"])
    tg["d"] = pd.to_datetime(tg["date"])
    src = r[["station_id", "date", "retention", "rain_n"]].rename(columns={"date": "d", "rain_n": "rain_days"})
    out = pd.merge_asof(tg.sort_values("d"), src.sort_values("d"), on="d", by="station_id",
                        direction="backward", allow_exact_matches=False)
    out = out[["station_id", "date", "retention", "rain_days"]]

    # 점검
    print(f"\n유지율 결측 {out['retention'].isna().mean():.1%} (2023년 첫 비 온 날 전 등)")
    print("유지율 분포:", out["retention"].describe()[["mean", "std", "min", "50%", "max"]].round(3).to_dict())
    last = out[out["date"] == out["date"].max()]["retention"]
    print(f"마지막 날 대여소별 유지율: 하위 10% {last.quantile(.1):.2f}, 중앙 {last.median():.2f}, "
          f"상위 10% {last.quantile(.9):.2f}")

    out.to_parquet(INTERIM / "retention.parquet", index=False)
    print(f"\n저장: data/interim/retention.parquet  {len(out):,}행")
    print("다음: python src/build_table.py → python -m src.train (실험 C가 생김)")


if __name__ == "__main__":
    main()
