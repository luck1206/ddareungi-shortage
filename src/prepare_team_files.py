"""
팀원 1·2가 보낸 원본 CSV를 build_table.py 가 읽는 형식으로 바꿔 data/interim/ 에 저장한다.
원본 파일은 읽기만 하고 건드리지 않는다.

실행 (저장소 루트에서):
  python -m src.prepare_team_files "<팀원 파일이 있는 폴더>"
  예) python -m src.prepare_team_files "C:/Users/.../팀프로젝트"
      → 그 아래에서 forecast.csv, station_grid.csv, station_info.csv,
        target_*.csv, history_features_*.csv 를 찾아 쓴다.

바꾸는 내용:
  target        stock_07→stock07, config.TARGET_COL→y, 기준1·기준2는 비교용으로 남김
                y 가 비어 있는 날(오전 관측 없음)은 뺀다
                격자 매핑이 없는 대여소(정보·좌표도 없음)는 뺀다
  station_info  capacity→docks, latitude→lat, longitude→lon, district→gu
  forecast      07~10시 값을 하루 1개로 요약
                  fcst_temp = 기온 평균, fcst_rain = 강수량 합, fcst_pop = 강수확률 최댓값
                  base_time = 발표 시각(HHMM)  ← 전날 17시(1700)인지 점검용
  lag_features  rentals_lag_1→rent_d1, rentals_lag_7→rent_d7, stock_17_lag_1→stock17_d1
                y_d7 은 정답 기준이 바뀔 수 있어서 '고른 정답'으로 다시 계산 (7일 전 같은 대여소의 y)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

OUT = ROOT / config.INTERIM


def find(src, pattern):
    files = sorted(src.rglob(pattern))
    if not files:
        sys.exit(f"[중단] {src} 아래에서 {pattern} 를 찾지 못함")
    return files


def read(files, **kw):
    return pd.concat([pd.read_csv(f, encoding="utf-8-sig", **kw) for f in files], ignore_index=True)


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    print(f"  저장 data/interim/{name}.parquet  {len(df):>9,}행  {list(df.columns)}")


def main():
    if len(sys.argv) < 2:
        sys.exit('사용법: python -m src.prepare_team_files "<팀원 파일 폴더>"')
    src = Path(sys.argv[1])
    print(f"원본 폴더: {src}\n정답 컬럼: {config.TARGET_COL}\n")

    # ── 격자 매핑 (팀원 1) ──
    grid = read(find(src, "station_grid.csv"))
    grid["station_id"] = grid["station_id"].astype(str)
    save(grid[["station_id", "nx", "ny"]], "station_grid")

    # ── 대여소 정보 (팀원 2) ──
    info = read(find(src, "station_info.csv"))
    info["station_id"] = info["station_id"].astype(str)
    info = info.rename(columns={"capacity": "docks", "latitude": "lat",
                                "longitude": "lon", "district": "gu"})
    save(info[["station_id", "docks", "lat", "lon", "gu"]], "station_info")

    # ── 정답 (팀원 2) ──
    tg = read(find(src, "target_20*.csv"), dtype={"station_id": str})
    n0 = len(tg)
    tg = tg.rename(columns={"stock_07": "stock07"})
    tg["y"] = tg[config.TARGET_COL]
    tg["y_base1"] = tg["shortage"]                         # 기준1 (비교용)
    tg["y_trans"] = tg["shortage_transition_07_10"]        # 기준2 (비교용)
    no_y = tg["y"].isna()
    no_grid = ~tg["station_id"].isin(grid["station_id"])
    print(f"  정답 원본 {n0:,}행 → 정답 없음(오전 관측 없음) {no_y.sum():,}행, "
          f"격자 없는 대여소 {tg.loc[no_grid, 'station_id'].nunique():,}곳 {no_grid.sum():,}행 제외")
    tg = tg[~no_y & ~no_grid].copy()
    for c in ("y", "y_base1", "y_trans"):
        tg[c] = tg[c].astype(int)
    save(tg[["station_id", "date", "stock07", "min_stock", "y", "y_base1", "y_trans"]], "target")

    # ── 과거 이력 (팀원 2) + y_d7 다시 계산 ──
    hist = read(find(src, "history_features_20*.csv"), dtype={"station_id": str})
    hist = hist.rename(columns={"rentals_lag_1": "rent_d1", "rentals_lag_7": "rent_d7",
                                "stock_17_lag_1": "stock17_d1"})
    hist = hist[["station_id", "date", "rent_d1", "rent_d7", "stock17_d1"]]
    prev = tg[["station_id", "date", "y"]].copy()
    prev["date"] = (pd.to_datetime(prev["date"]) + pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
    hist = hist.merge(prev.rename(columns={"y": "y_d7"}), on=["station_id", "date"], how="left")
    print(f"  y_d7(7일 전 정답) 결측 {hist['y_d7'].isna().mean():.1%}  (7일 전 관측이 없거나 기간 밖)")
    save(hist, "lag_features")

    # ── 기상예보 (팀원 1) ──
    fc = read(find(src, "forecast.csv"))
    hrs = ["07", "08", "09", "10"]
    out = fc[["date", "nx", "ny"]].copy()
    out["fcst_temp"] = fc[[f"temperature_{h}" for h in hrs]].mean(axis=1)
    out["fcst_rain"] = fc[[f"precipitation_{h}" for h in hrs]].sum(axis=1, min_count=1)
    out["fcst_pop"] = fc[[f"rain_probability_{h}" for h in hrs]].max(axis=1)
    issued = pd.to_datetime(fc["forecast_issued_at"])
    out["base_time"] = issued.dt.hour * 100 + issued.dt.minute
    # 발표 시각 점검: 전날 17시가 아닌 줄이 있으면 경고
    bad = issued.notna() & ((issued.dt.hour != config.FCST_ISSUE) |
                            (issued.dt.normalize() != pd.to_datetime(fc["date"]) - pd.Timedelta(days=1)))
    print(f"  예보 발표 시각이 '전날 {config.FCST_ISSUE}시'가 아닌 줄: {bad.sum():,}  "
          f"(발표 시각 비어 있음 {issued.isna().mean():.1%})")
    save(out, "forecast")

    print("\n다음: build_table.py 의 USE_FAKE = False 확인 후  python src/build_table.py")


if __name__ == "__main__":
    main()
