import argparse
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "data" / "interim" / "weather_forecast"

def main():
    parser = argparse.ArgumentParser(description="시간별 예보를 날짜·격자별 CSV로 변환")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "data/interim/forecast.csv")
    args = parser.parse_args()
    if args.input is None:
        full = BASE_DIR / "forecast_2023_2025.csv"
        args.input = full if full.is_file() else BASE_DIR / "forecast_PARTIAL_2023_2025.csv"

    # 기존 기상예보 데이터 불러오기
    df = pd.read_csv(
        args.input
    )

    # 날짜 및 발표시각 형식 통일
    df["date"] = pd.to_datetime(
        df["date"], errors="raise"
    ).dt.normalize()

    df["forecast_issued_at"] = pd.to_datetime(
        df["forecast_issued_at"], errors="raise"
    )

    # 예측 대상일의 전날 17시
    expected_issue = (
        df["date"]
        - pd.Timedelta(days=1)
        + pd.Timedelta(hours=17)
    )

    # 전날 17시 발표 예보만 추출
    df = df[
        (df["forecast_issued_at"] == expected_issue)
        & df["hour"].isin([7, 8, 9, 10])
        & df["date"].between("2023-01-01", "2025-12-31")
    ].copy()

    if df.empty:
        raise ValueError("조건에 해당하는 예보가 없습니다.")

    # 중복 데이터 검사
    keys = ["date", "nx", "ny", "hour"]

    if df.duplicated(keys).any():
        raise ValueError("중복 데이터가 존재합니다.")

    # 결측값 및 비정상값 처리
    variables = [
        "temperature",
        "precipitation",
        "rain_probability"
    ]

    for col in variables:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[variables] = df[variables].replace(
        [-99, np.inf, -np.inf], np.nan
    )

    df.loc[
        ~df["temperature"].between(-80, 60),
        "temperature"
    ] = np.nan

    df.loc[
        df["precipitation"] < 0,
        "precipitation"
    ] = np.nan

    df.loc[
        ~df["rain_probability"].between(0, 100),
        "rain_probability"
    ] = np.nan

    # 날짜 × 격자 단위로 변환
    forecast = df.pivot(
        index=["date", "nx", "ny"],
        columns="hour",
        values=variables
    )

    # 07~10시 컬럼을 모두 생성
    required = pd.MultiIndex.from_product(
        [variables, [7, 8, 9, 10]]
    )

    forecast = forecast.reindex(columns=required)

    forecast.columns = [
        f"{variable}_{hour:02d}"
        for variable, hour in forecast.columns
    ]

    forecast = forecast.reset_index()

    # 실제 발표시각 추가
    issued = df[
        ["date", "nx", "ny", "forecast_issued_at"]
    ].drop_duplicates()

    forecast = forecast.merge(
        issued,
        on=["date", "nx", "ny"],
        how="left",
        validate="one_to_one"
    )

    # 전체 날짜 및 격자 조합 생성
    dates = pd.DataFrame({
        "date": pd.date_range(
            "2023-01-01",
            "2025-12-31"
        )
    })

    grids = df[["nx", "ny"]].drop_duplicates()

    if len(grids) != 34:
        raise ValueError("기존 34개 격자와 개수가 다릅니다.")

    calendar_grid = dates.merge(grids, how="cross")

    # 미수집 날짜는 빈칸으로 유지
    forecast = calendar_grid.merge(
        forecast,
        on=["date", "nx", "ny"],
        how="left",
        validate="one_to_one"
    )

    forecast = forecast.sort_values(
        ["date", "nx", "ny"]
    )

    feature_columns = [
        f"{variable}_{hour:02d}"
        for variable in variables
        for hour in [7, 8, 9, 10]
    ]

    forecast["date"] = forecast["date"].dt.strftime(
        "%Y-%m-%d"
    )

    forecast = forecast[
        ["date", "nx", "ny", "forecast_issued_at"]
        + feature_columns
    ]

    # 결과 저장
    output = args.output

    # 기존 결과 파일을 실수로 덮어쓰지 않음
    if output.exists():
        raise FileExistsError(
            "기존 forecast.csv를 백업한 후 실행하세요."
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".csv.tmp")

    forecast.to_csv(
        temp,
        index=False,
        encoding="utf-8-sig",
        na_rep=""
    )

    temp.replace(output)

    # 검증 결과 출력
    complete = forecast[feature_columns].notna().all(axis=1)

    print("전체 행 수:", len(forecast))
    print("정상 예보 행 수:", complete.sum())
    print("결측 포함 행 수:", (~complete).sum())
    print("중복 행 수:",
          forecast.duplicated(["date", "nx", "ny"]).sum())

    print("\n결측 날짜:")
    print(forecast.loc[~complete, "date"].unique())

    print("\n저장 완료:", output)

if __name__ == "__main__":
    main()
