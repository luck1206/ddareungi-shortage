"""
final_table 만들기: 팀원 1·2가 만든 표들을 (대여소, 날짜) 기준으로 합친다.

실행 (저장소 루트에서):
  python src/build_table.py          # USE_FAKE = True 면 가짜 데이터로 테스트

결과:
  data/processed/final_table.parquet   모델이 읽는 표 (GitHub 제외 폴더)
  outputs/tables/merge_log.csv         단계별 행 수·결합 실패 비율 (보고서용)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

USE_FAKE = False  # True 로 바꾸면 가짜 데이터로 코드만 테스트

INTERIM = ROOT / config.INTERIM
PROCESSED = ROOT / config.PROCESSED
TABLES = ROOT / config.OUTPUTS / "tables"


# ───────────────────────── 1. 입력 표 읽기 ─────────────────────────
def make_fake(n_station=50, seed=config.SEED):
    """진짜 파일과 컬럼이 똑같은 가짜 표를 만든다. 코드가 돌아가는지 확인용."""
    rng = np.random.default_rng(seed)
    st = [f"ST-{i}" for i in range(1, n_station + 1)]
    dates = pd.date_range(config.START, config.END, freq="D").strftime("%Y-%m-%d")
    grids = [(60, 127), (61, 127), (60, 126), (59, 126), (61, 126)]

    base = pd.MultiIndex.from_product([st, dates], names=["station_id", "date"]).to_frame(index=False)
    n = len(base)

    target = base.copy()
    target["stock07"] = rng.integers(0, 15, n)
    target["min_stock"] = np.maximum(target["stock07"] - rng.integers(0, 10, n), 0)
    target["y"] = (target["min_stock"] <= 2).astype(int)

    station_info = pd.DataFrame({
        "station_id": st,
        "docks": rng.integers(5, 30, n_station),
        "lat": 37.5 + rng.random(n_station) * 0.1,
        "lon": 126.9 + rng.random(n_station) * 0.1,
        "gu": rng.choice(["종로구", "중구", "마포구"], n_station),
    })

    station_grid = pd.DataFrame({"station_id": st})
    pick = rng.integers(0, len(grids), n_station)
    station_grid["nx"] = [grids[i][0] for i in pick]
    station_grid["ny"] = [grids[i][1] for i in pick]

    forecast = pd.MultiIndex.from_product([grids, dates], names=["grid", "date"]).to_frame(index=False)
    forecast["nx"] = forecast["grid"].str[0]
    forecast["ny"] = forecast["grid"].str[1]
    forecast = forecast.drop(columns="grid")
    m = len(forecast)
    forecast["fcst_temp"] = rng.normal(12, 10, m).round(1)
    forecast["fcst_rain"] = np.where(rng.random(m) < 0.2, rng.exponential(3, m), 0).round(1)
    forecast["fcst_pop"] = rng.integers(0, 11, m) * 10
    forecast["base_time"] = 1700

    holidays = pd.DataFrame({"date": ["2023-01-01", "2023-03-01", "2024-01-01", "2025-01-01"],
                             "is_holiday": 1})

    lags = base.copy()
    lags["rent_d1"] = rng.integers(0, 30, n)
    lags["rent_d7"] = rng.integers(0, 30, n)
    lags["y_d7"] = rng.integers(0, 2, n)
    lags["stock17_d1"] = rng.integers(0, 15, n)

    return dict(target=target, station_info=station_info, station_grid=station_grid,
                forecast=forecast, holidays=holidays, lags=lags, retention=None)


def read_real():
    """팀원 1·2가 드라이브에 올린 파일을 data/interim/ 에 받아 두고 읽는다."""
    def rd(name, required=True):
        for ext in (".parquet", ".csv"):
            p = INTERIM / f"{name}{ext}"
            if p.exists():
                return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p, encoding="utf-8-sig")
        if required:
            sys.exit(f"파일 없음: data/interim/{name}.parquet (또는 .csv)")
        return None

    return dict(target=rd("target"), station_info=rd("station_info"), station_grid=rd("station_grid"),
                forecast=rd("forecast"), holidays=rd("holidays"), lags=rd("lag_features"),
                retention=rd("retention", required=False))


# ───────────────────────── 2. 키 정리와 점검 ─────────────────────────
def clean_keys(df):
    """키 형식 통일: 대여소 ID는 문자열, 날짜는 'YYYY-MM-DD' 문자열, 격자는 정수."""
    df = df.copy()
    if "station_id" in df:
        df["station_id"] = df["station_id"].astype(str).str.strip()
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for c in ("nx", "ny"):
        if c in df:
            df[c] = df[c].astype(int)
    return df


def check_unique(df, keys, name):
    """오른쪽 표의 키가 중복되면 결합 후 행이 늘어난다. 결합 전에 막는다."""
    dup = df.duplicated(keys).sum()
    if dup:
        print(df[df.duplicated(keys, keep=False)].sort_values(keys).head(10).to_string())
        sys.exit(f"[중단] {name}: {keys} 기준 중복 {dup:,}행 → 만든 사람에게 확인")


# ───────────────────────── 3. 결합 ─────────────────────────
log = []


def merge_log(left, right, on, name):
    """left 기준으로 붙이고, 행 수와 '붙지 않은 행' 비율을 기록한다."""
    check_unique(right, on, name)
    out = left.merge(right, on=on, how="left")
    new_cols = [c for c in right.columns if c not in on]
    fail = out[new_cols].isna().all(axis=1).mean()
    log.append({"단계": name, "결합 키": "+".join(on), "결합 전": len(left),
                "결합 후": len(out), "결합 실패 비율": round(fail, 4)})
    print(f"  {name:<12} {len(left):>9,} → {len(out):>9,}행   결합 실패 {fail:6.1%}")
    assert len(out) == len(left), "행 수가 바뀜 → 키 중복 확인"
    return out


def build(t):
    t = {k: (clean_keys(v) if v is not None else None) for k, v in t.items()}

    df = t["target"]
    check_unique(df, ["station_id", "date"], "target")
    print(f"  {'정답(시작)':<12} {len(df):>9,}행")

    df = merge_log(df, t["station_info"], ["station_id"], "대여소정보")
    df = merge_log(df, t["station_grid"], ["station_id"], "격자매핑")
    df = merge_log(df, t["forecast"], ["nx", "ny", "date"], "예보")
    df = merge_log(df, t["holidays"], ["date"], "공휴일")
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)   # 공휴일 표에 없으면 평일
    df = merge_log(df, t["lags"], ["station_id", "date"], "과거이력")
    if t["retention"] is not None:
        df = merge_log(df, t["retention"], ["station_id", "date"], "유지율")

    d = pd.to_datetime(df["date"])
    df["dow"] = d.dt.dayofweek          # 0=월 ... 6=일
    df["month"] = d.dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

    # 상호작용: 유지율은 '내일 비가 올 때'만 의미가 있다 → 강수확률과 곱한다
    #   ret_x_pop  = 유지율 × 강수확률(0~1)       : 비 와도 탈 사람이 남는 정도
    #   drop_x_pop = (1 - 유지율) × 강수확률(0~1) : 비 때문에 줄어들 수요
    if "retention" in df:
        p = df["fcst_pop"] / 100
        df["ret_x_pop"] = df["retention"] * p
        df["drop_x_pop"] = (1 - df["retention"]) * p

    # 과거 부족 비율 (실험 F): 그 대여소가 '전에 얼마나 자주' 부족했나
    #   short_rate_dow = 같은 요일만 본 과거 부족 비율
    #   short_rate_all = 모든 날을 본 과거 부족 비율
    # shift(1)로 오늘 정답은 빼고 그 전까지만 평균 낸다. D-1 정답은 D-1 10시에 확정되므로
    # 전날 18시 예측에 써도 누수가 아니다. 과거 기록이 2일 미만이면 결측.
    s = df.sort_values("date")
    for name, keys in [("short_rate_dow", ["station_id", "dow"]),
                       ("short_rate_all", ["station_id"])]:
        df[name] = s.groupby(keys)["y"].transform(
            lambda x: x.shift(1).expanding(min_periods=2).mean())
    return df


# ───────────────────────── 4. 실행 ─────────────────────────
def main():
    print("1) 입력 읽기:", "가짜 데이터" if USE_FAKE else "data/interim/")
    tables = make_fake() if USE_FAKE else read_real()

    print("\n2) 결합")
    df = build(tables)

    print("\n3) 최종 점검")
    print(f"  최종 {len(df):,}행 × {df.shape[1]}열, 대여소 {df['station_id'].nunique():,}곳, "
          f"기간 {df['date'].min()} ~ {df['date'].max()}")
    print(f"  부족(y=1) 비율: {df['y'].mean():.1%}")
    miss = df.isna().mean()
    miss = miss[miss > 0].sort_values(ascending=False)
    print("  결측 있는 컬럼:", "없음" if miss.empty else "")
    for c, v in miss.items():
        print(f"    {c:<14} {v:.1%}")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "final_table.parquet", index=False)
    pd.DataFrame(log).to_csv(TABLES / "merge_log.csv", index=False, encoding="utf-8-sig")
    print("\n저장: data/processed/final_table.parquet, outputs/tables/merge_log.csv")


if __name__ == "__main__":
    main()
