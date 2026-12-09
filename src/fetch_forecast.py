# -*- coding: utf-8 -*-
"""
기상청 API허브 - 단기예보 전국 격자 중 서울 따릉이 관련 34개 격자 수집

기간: 2023-01-01 ~ 2025-12-31
예보 발표: 대상 날짜의 전날 17:00 KST
예보 대상: 다음 날 07, 08, 09, 10시 KST
요소: TMP(기온), PCP(1시간 강수량), POP(강수확률)

사용법:
  1) python -m pip install requests pandas python-dotenv
  2) python src/fetch_forecast.py
  3) 기존 정상 파일을 건너뛰고 누락 날짜를 다시 수집합니다.
     전체 결측 응답은 기록 후 다음 날짜로 넘어갑니다.

안전장치:
  - API 인증키를 코드에 저장하지 않음
  - 매일 진행 상황 표시 및 오류 자동 재시도
  - 정상적인 기존 CSV는 다시 다운로드하지 않음
  - 기존 forecast_daily_v2 우선, forecast_daily도 필요하면 재활용
  - 검증 실패한 기존 파일은 forecast_invalid_backup에 보존
  - 일일 CSV를 안전하게 저장한 뒤, 모든 날짜가 완성되면 최종 통합

참고: 날짜별 136행/전체 149,056행이 생성되어도 기상 관측소-격자
대응 및 전체 대여소 포함 여부는 별도 검증이 필요합니다.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import argparse
import os
from pathlib import Path
import json
import math
import re
import shutil
import sys
import time

import pandas as pd
import requests
from dotenv import load_dotenv


# ==================== 1. 설정 ====================
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
HOURS = (7, 8, 9, 10)
VARIABLES = ("TMP", "PCP", "POP")

TEST_MODE = False               # 하루치만 검사하려면 True
TEST_DATE = "2024-02-25"       # 표본 검증에 사용했던 날짜
MAX_WORKERS = 2                 # 과도한 병렬 요청 방지
MAX_RETRIES = 5
PAUSE_BETWEEN_HOURS = 0.5       # 시간대별 호출 사이 잠깐 대기
MAX_GRID_RETRIES = 2           # 서울 격자 전체 -99일 때 추가 재요청
MAX_CONSECUTIVE_FAILED_DAYS = 5   # 예상 밖 날짜에 연속 문제가 발생하면 안전 중지
# 이전에 조회 보류했던 2023-06-25~2023-07-14도 모두 재조회합니다.
HTTP_TIMEOUT = (10, 45)        # (접속 제한 초, 응답 제한 초)

API_URL = "https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-dfs_shrt_grd"
GRID_WIDTH = 149
GRID_HEIGHT = 253
GRID_BY_X = {
    57: [125, 126, 127],
    58: [124, 125, 126, 127],
    59: [124, 125, 126, 127, 128, 129],
    60: [124, 125, 126, 127, 128, 129],
    61: [124, 125, 126, 127, 128, 129],
    62: [124, 125, 126, 127, 128, 129],
    63: [125, 126, 127],
}
GRIDS = [(x, y) for x, ys in GRID_BY_X.items() for y in ys]
if len(GRIDS) != 34 or len(set(GRIDS)) != 34:
    raise RuntimeError("격자 설정 오류: 34개의 서로 다른 격자가 필요합니다.")

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "data" / "interim" / "weather_forecast"
# 기존 수집 폴더는 --work-dir로 지정하여 재사용할 수 있습니다.
DAILY_DIR = BASE_DIR / "forecast_daily_v2"
OLD_DAILY_DIR = BASE_DIR / "forecast_daily"
BACKUP_DIR = BASE_DIR / "forecast_invalid_backup"
VALIDATION_DIR = BASE_DIR / "forecast_validation"

COLUMNS = [
    "date", "hour", "forecast_issued_at", "nx", "ny",
    "temperature", "precipitation", "rain_probability",
]
VALUE_COLS = ["temperature", "precipitation", "rain_probability"]
EXPECTED_DAILY_ROWS = len(GRIDS) * len(HOURS)
EXPECTED_KEYS = {(hour, x, y) for hour in HOURS for (x, y) in GRIDS}

# 2024-02-24 17시 발표 예보 / (60, 127) / 2024-02-25 07~10시.
# 실제 내려받은 별도의 기상자료개방포털 기온 CSV와 비교한 표본.
# 이 값은 코드가 잘못된 격자를 읽는지 탐지하는 체크포인트이며,
# 전체 격자의 위치가 검증되었다는 뜻은 아닙니다.
REFERENCE_DATE = "2024-02-25"
REFERENCE_GRID = (60, 127)
REFERENCE_TEMPERATURES = {7: 1.0, 8: 2.0, 9: 2.0, 10: 3.0}


class NationwideMissingError(RuntimeError):
    """요청한 시각/변수의 전국 격자가 모두 -99인 경우."""


class APIStopError(RuntimeError):
    """인증/권한 또는 호출 제한 때문에 전체 요청을 중단해야 하는 경우."""


def log_failure(date_str: str, error: str) -> None:
    # 강제 종료해도 이미 기록한 오류를 보존하기 위해 즉시 추가 저장합니다.
    with (VALIDATION_DIR / "collection_errors.log").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {date_str} | {error}\n")


def expected_issued_at(day: pd.Timestamp) -> str:
    return (day - timedelta(days=1)).strftime("%Y-%m-%d") + " 17:00"


def parse_api_values(content: str, date: str, hour: int, variable: str) -> list[float]:
    """API 기본 CSV 응답에서 149 x 253개의 숫자를 읽습니다."""
    tokens = [v for v in re.split(r"[,\s]+", content.strip()) if v]
    try:
        values = [float(v) for v in tokens]
    except ValueError:
        raise RuntimeError(
            f"{date} {hour:02d}시 {variable}: 응답에 숫자 이외의 내용이 있습니다. "
            "API 이용 권한, 요청 시각 또는 응답 형식을 확인하세요."
        ) from None

    wanted = GRID_WIDTH * GRID_HEIGHT
    if len(values) != wanted or not all(math.isfinite(v) for v in values):
        raise RuntimeError(
            f"{date} {hour:02d}시 {variable}: 격자값 개수/형식 오류 "
            f"(수신 {len(values)}개, 예상 {wanted}개)"
        )
    return values


def request_grid(
    tmfc: str, tmef: str, variable: str, api_key: str, date: str, hour: int
) -> list[float]:
    params = {"tmfc": tmfc, "tmef": tmef, "vars": variable, "authKey": api_key}

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(API_URL, params=params, timeout=HTTP_TIMEOUT)
        except requests.RequestException:
            # 예외 문구에 authKey가 들어갈 수 있으므로 원문을 인쇄하지 않습니다.
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"{date} {hour:02d}시 {variable}: 네트워크 오류 "
                    f"({MAX_RETRIES}회 시도 후 중단)"
                ) from None
            delay = min(2**attempt, 30)
            print(f"    [재시도] {hour:02d}시 {variable}: 연결 오류, {delay}초 후 재요청", flush=True)
            time.sleep(delay)
            continue

        if response.status_code in (401, 403):
            raise APIStopError(
                f"{date} {hour:02d}시 {variable}: HTTP {response.status_code} "
                "인증/권한 오류. API허브 인증키와 신청한 서비스의 이용 권한을 확인하세요."
            )

        if response.status_code == 429 or 500 <= response.status_code <= 599:
            if attempt == MAX_RETRIES:
                error_type = APIStopError if response.status_code == 429 else RuntimeError
                raise error_type(
                    f"{date} {hour:02d}시 {variable}: HTTP {response.status_code}, "
                    f"{MAX_RETRIES}회 시도 후 중단"
                )
            delay = min(2**attempt, 30)
            print(
                f"    [재시도] {hour:02d}시 {variable}: HTTP {response.status_code}, "
                f"{delay}초 후 재요청", flush=True
            )
            time.sleep(delay)
            continue

        if response.status_code != 200:
            raise RuntimeError(
                f"{date} {hour:02d}시 {variable}: HTTP {response.status_code} 요청 실패"
            )

        return parse_api_values(response.text, date, hour, variable)

    raise RuntimeError(f"{date} {hour:02d}시 {variable}: 알 수 없는 요청 실패")


def grid_value(values: list[float], nx: int, ny: int):
    """격자 배열의 X가 먼저 증가한다고 가정하여 추출합니다."""
    index = (ny - 1) * GRID_WIDTH + (nx - 1)
    result = values[index]
    return None if result == -99.0 else result


def reference_check(frame: pd.DataFrame, date_str: str) -> None:
    if date_str != REFERENCE_DATE:
        return
    sample = frame.loc[
        (frame["nx"] == REFERENCE_GRID[0]) &
        (frame["ny"] == REFERENCE_GRID[1]),
        ["hour", "temperature"],
    ]
    actual = dict(zip(sample["hour"].astype(int), sample["temperature"]))
    for hour, expected in REFERENCE_TEMPERATURES.items():
        got = actual.get(hour)
        if pd.isna(got) or got != expected:
            raise RuntimeError(
                f"기준 격자 표본 불일치: {date_str} (60,127) {hour:02d}시 "
                f"기온 예상 {expected}, 실제 {got}. 격자 인덱스와 예보시각 확인 필요."
            )
    print("    [표본 검증] 2024-02-25 (60,127) 기온 07~10시 모두 일치", flush=True)


def check_daily_file(path: Path, day: pd.Timestamp) -> tuple[bool, str]:
    """파일이 존재한다고 무조건 건너뛰지 않고, 내부 136행을 검사합니다."""
    if not path.is_file():
        return False, "파일 없음"
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
        if not set(COLUMNS).issubset(df.columns):
            return False, "필수 컬럼 부족"
        if len(df) != EXPECTED_DAILY_ROWS:
            return False, f"행 수 오류: {len(df)}행"
        if not (df["date"].astype(str) == day.strftime("%Y-%m-%d")).all():
            return False, "날짜 불일치"
        issued = expected_issued_at(day)
        if not df["forecast_issued_at"].astype(str).isin([issued, issued + ":00"]).all():
            return False, "전날 17시 발표시각 불일치"
        for name in ("hour", "nx", "ny", *VALUE_COLS):
            df[name] = pd.to_numeric(df[name], errors="raise")
        if df[["hour", "nx", "ny"]].isna().any().any():
            return False, "시간/격자 식별값 결측"
        keys = set(zip(df["hour"], df["nx"], df["ny"]))
        if len(keys) != EXPECTED_DAILY_ROWS or keys != EXPECTED_KEYS:
            return False, "날짜별 시간-격자 조합 누락/중복"
        for name in VALUE_COLS:
            non_null = df[name].dropna()
            if len(non_null) == 0:
                return False, f"{name} 전체 결측"
            if (non_null == -99).any():
                return False, f"{name}에 -99 결측 표지가 남아 있음"
            if not non_null.map(math.isfinite).all():
                return False, f"{name}에 무한대/비정상값 포함"
        if ((df["temperature"].dropna() < -80) |
                (df["temperature"].dropna() > 60)).any():
            return False, "비정상적인 기온 범위"
        if ((df["precipitation"].dropna() < 0) |
                (df["precipitation"].dropna() > 500)).any():
            return False, "비정상적인 강수량 범위"
        if ((df["rain_probability"].dropna() < 0) |
                (df["rain_probability"].dropna() > 100)).any():
            return False, "POP 값 범위 오류"
        if df[VALUE_COLS].isna().any().any():
            return False, "기상변수 결측값 존재"
        reference_check(df, day.strftime("%Y-%m-%d"))
        return True, "정상"
    except Exception as err:
        # 파일 내부 오류가 있을 때 예외가 출력될 수 있으나 키는 포함되지 않습니다.
        return False, f"CSV 검증 실패: {type(err).__name__}: {err}"


def preserve_invalid_file(path: Path, reason: str) -> None:
    BACKUP_DIR.mkdir(exist_ok=True)
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = BACKUP_DIR / f"{path.stem}_{suffix}.invalid.csv"
    shutil.move(str(path), str(backup))
    print(f"    [보관] 검증에 실패한 기존 CSV를 백업: {path.name} ({reason})", flush=True)


def backup_existing_file(path: Path, reason: str) -> None:
    # 교체 직전 복사하므로 실패해도 기존 파일이 원래 자리에 남습니다.
    BACKUP_DIR.mkdir(exist_ok=True)
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = BACKUP_DIR / f"{path.stem}_{suffix}.invalid.csv"
    shutil.copy2(path, backup)
    print(f"    [백업] {path.name} ({reason})", flush=True)


def publish_combined(temp: Path, output: Path) -> None:
    """Keep the prior aggregate before publishing an updated aggregate."""
    if output.is_file():
        if output.read_bytes() == temp.read_bytes():
            temp.unlink()
            return
        archive = BASE_DIR / "forecast_integrated_backup"
        archive.mkdir(exist_ok=True)
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        shutil.copy2(output, archive / f"{output.stem}_{suffix}.csv")
    temp.replace(output)


def build_day(day: pd.Timestamp, key: str, executor: ThreadPoolExecutor) -> Path:
    date_str = day.strftime("%Y-%m-%d")
    path = DAILY_DIR / f"forecast_{date_str}.csv"

    # 먼저 현재 주력 폴더(forecast_daily_v2)의 정상 파일을 사용합니다.
    if path.is_file():
        ok, reason = check_daily_file(path, day)
        if ok:
            print(f"[건너뜀] {date_str}: forecast_daily_v2 정상 파일", flush=True)
            return path
        # 기존 파일은 새 정상 파일이 준비될 때까지 그대로 둡니다.

    # 예전 forecast_daily 폴더에 정상 파일이 있으면 복사하여 재사용합니다.
    old_path = OLD_DAILY_DIR / path.name
    if old_path.is_file():
        ok, _ = check_daily_file(old_path, day)
        if ok:
            tmp = path.with_suffix(".csv.tmp")
            shutil.copyfile(old_path, tmp)
            if path.is_file():
                backup_existing_file(path, reason)
            tmp.replace(path)
            print(f"[재사용] {date_str}: forecast_daily → forecast_daily_v2", flush=True)
            return path

    previous = day - timedelta(days=1)
    tmfc = previous.strftime("%Y%m%d") + "17"
    issued_at = expected_issued_at(day)
    rows = []

    print(f"[시작] {date_str}: 예보 발표 {issued_at}", flush=True)
    for hour in HOURS:
        tmef = day.strftime("%Y%m%d") + f"{hour:02d}"
        futures = {
            variable: executor.submit(
                request_grid, tmfc, tmef, variable, key, date_str, hour
            )
            for variable in VARIABLES
        }
        data = {}
        for variable, future in futures.items():
            try:
                data[variable] = future.result()
            except Exception as error:
                # 인증/한도 오류의 종류를 유지하고 인증키가 포함된 URL은 출력하지 않습니다.
                if isinstance(error, APIStopError):
                    raise
                raise RuntimeError(
                    f"{date_str} {hour:02d}시 {variable}: "
                    f"{error if isinstance(error, RuntimeError) else type(error).__name__}"
                ) from None

        # HTTP 200이어도 선택 격자가 모두 -99인 경우가 있습니다.
        # 서버의 일시적 문제라면 재요청하고, 계속 그렇다면 값을 만들지 않습니다.
        for variable in VARIABLES:
            for retry in range(MAX_GRID_RETRIES + 1):
                if not all(grid_value(data[variable], nx, ny) is None for nx, ny in GRIDS):
                    break
                nationwide_valid = sum(value != -99.0 for value in data[variable])
                if retry == MAX_GRID_RETRIES:
                    error_type = NationwideMissingError if nationwide_valid == 0 else RuntimeError
                    raise error_type(
                        f"{date_str} {hour:02d}시 {variable}: 선택한 34개 격자 모두 -99. "
                        f"전국 {GRID_WIDTH * GRID_HEIGHT}개 중 유효값 {nationwide_valid}개. "
                        "서버에 해당 예보가 없는지 또는 격자 인덱스가 잘못되었는지 확인 필요"
                    )
                delay = 2 * (retry + 1)
                print(
                    f"    [재시도] {hour:02d}시 {variable}: 34개 모두 -99 "
                    f"(전국 유효 {nationwide_valid}개), {delay}초 뒤 다시 요청",
                    flush=True,
                )
                time.sleep(delay)
                data[variable] = request_grid(tmfc, tmef, variable, key, date_str, hour)

        for nx, ny in GRIDS:
            rows.append({
                "date": date_str,
                "hour": hour,
                "forecast_issued_at": issued_at,
                "nx": nx,
                "ny": ny,
                "temperature": grid_value(data["TMP"], nx, ny),
                "precipitation": grid_value(data["PCP"], nx, ny),
                "rain_probability": grid_value(data["POP"], nx, ny),
            })
        print(f"    [완료] {hour:02d}시 예보 34개 격자 × 3개 변수", flush=True)
        time.sleep(PAUSE_BETWEEN_HOURS)

    df = pd.DataFrame(rows, columns=COLUMNS)
    reference_check(df, date_str)
    temp_path = path.with_suffix(".csv.tmp")
    df.to_csv(temp_path, index=False, encoding="utf-8-sig")
    valid, reason = check_daily_file(temp_path, day)
    if not valid:
        preserve_invalid_file(temp_path, reason)
        raise RuntimeError(f"{date_str}: 새로 수집한 파일 검증 실패: {reason}")
    if path.is_file():
        backup_existing_file(path, "기존 CSV 검증 실패")
    temp_path.replace(path)
    print(
        f"[저장] {date_str}: {len(df)}행, 결측 {int(df[VALUE_COLS].isna().sum().sum())}개",
        flush=True,
    )
    return path


def integrate(all_days: pd.DatetimeIndex, test_mode: bool) -> Path:
    files = []
    for day in all_days:
        file = DAILY_DIR / f"forecast_{day:%Y-%m-%d}.csv"
        valid, reason = check_daily_file(file, day)
        if not valid:
            raise RuntimeError(f"통합 중단: {file.name} 검증 실패 ({reason})")
        files.append(file)

    combined = pd.concat(
        (pd.read_csv(file, encoding="utf-8-sig")[COLUMNS] for file in files),
        ignore_index=True,
    )
    expected_rows = len(all_days) * EXPECTED_DAILY_ROWS
    if len(combined) != expected_rows:
        raise RuntimeError(f"최종 행 수 오류: {len(combined)} / {expected_rows}")
    if combined.duplicated(["date", "hour", "nx", "ny"]).any():
        raise RuntimeError("최종 데이터에 중복된 날짜·시간·격자 행이 있습니다.")

    output = BASE_DIR / (
        "forecast_test_1day.csv" if test_mode else "forecast_2023_2025.csv"
    )
    tmp = output.with_suffix(".csv.tmp")
    combined.to_csv(tmp, index=False, encoding="utf-8-sig")
    publish_combined(tmp, output)

    report = {
        "status": "csv_complete_data_quality_pending",
        "test_mode": test_mode,
        "date_min": str(combined["date"].min()),
        "date_max": str(combined["date"].max()),
        "dates": len(all_days),
        "hours": list(HOURS),
        "unique_grids": len(GRIDS),
        "expected_rows": expected_rows,
        "actual_rows": len(combined),
        "duplicate_keys": int(combined.duplicated(["date", "hour", "nx", "ny"]).sum()),
        "missing_by_column": {key: int(value) for key, value in combined.isna().sum().items()},
        "source": "KMA APIHub nph-dfs_shrt_grd; previous-day 17:00 KST issuance",
        "variables": {"temperature": "TMP", "precipitation": "PCP", "rain_probability": "POP"},
        "grid_index": "(ny - 1) * 149 + (nx - 1); one reference grid checked",
        "station_coverage_verified": False,
        "note": "행 수 검증만으로 모든 따릉이 대여소가 34개 격자에 포함되었음은 보장되지 않음."
    }
    report_path = VALIDATION_DIR / (
        "collection_report_test.json" if test_mode else "collection_report_2023_2025.json"
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 수집 및 통합 완료 ===", flush=True)
    print(f"최종 CSV: {output}", flush=True)
    print(f"검증 보고서: {report_path}", flush=True)
    print(f"전체 행 수: {len(combined):,} / 예상 {expected_rows:,}", flush=True)
    print(f"결측값 합계: {int(combined[VALUE_COLS].isna().sum().sum()):,}", flush=True)
    print("주의: 전체 대여소의 34개 격자 포함 여부는 별도로 검증해야 합니다.", flush=True)
    return output


def main() -> None:
    global BASE_DIR, DAILY_DIR, OLD_DAILY_DIR, BACKUP_DIR, VALIDATION_DIR, TEST_MODE, TEST_DATE
    parser = argparse.ArgumentParser(description="기상청 과거 단기예보 수집")
    parser.add_argument("--work-dir", type=Path, default=BASE_DIR,
                        help="기존 forecast_daily_v2 등이 있는 작업 폴더")
    parser.add_argument("--test-date", help="하루치만 수집: YYYY-MM-DD")
    args = parser.parse_args()
    BASE_DIR = args.work_dir.resolve()
    DAILY_DIR = BASE_DIR / "forecast_daily_v2"
    OLD_DAILY_DIR = BASE_DIR / "forecast_daily"
    BACKUP_DIR = BASE_DIR / "forecast_invalid_backup"
    VALIDATION_DIR = BASE_DIR / "forecast_validation"
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    if args.test_date:
        TEST_MODE, TEST_DATE = True, args.test_date
    all_days = pd.date_range(START_DATE, END_DATE, freq="D")
    dates = pd.DatetimeIndex([pd.Timestamp(TEST_DATE)]) if TEST_MODE else all_days
    if TEST_MODE and not (all_days[0] <= dates[0] <= all_days[-1]):
        raise RuntimeError("TEST_DATE가 전체 수집 기간 밖에 있습니다.")

    print(f"수집 기간: {dates[0]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d}", flush=True)
    print(f"대상: {len(dates):,}일, {len(GRIDS)}개 격자, 1일 {EXPECTED_DAILY_ROWS}행", flush=True)
    print(f"기존 CSV 확인 폴더: {DAILY_DIR}", flush=True)
    print("기존 정상 CSV는 건너뛰고, 오류가 있는 파일만 다시 수집합니다.", flush=True)

    # 기존 파일이 전부 있다면 인증키를 요구하지 않고 통합만 할 수 있습니다.
    # 주력 폴더와 예전 폴더 양쪽을 함께 확인합니다.
    all_present = True
    for day in dates:
        name = f"forecast_{day:%Y-%m-%d}.csv"
        primary_ok = check_daily_file(DAILY_DIR / name, day)[0]
        backup_ok = check_daily_file(OLD_DAILY_DIR / name, day)[0] if not primary_ok else False
        if not (primary_ok or backup_ok):
            all_present = False
            break
    key = ""
    if not all_present:
        load_dotenv(ROOT / ".env")
        key = (os.getenv("KMA_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("저장소 루트의 .env에 KMA_API_KEY를 설정하세요.")

    failures = {}
    consecutive_failures = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for index, day in enumerate(dates, 1):
            date_str = day.strftime("%Y-%m-%d")
            print(f"\n진행 {index}/{len(dates)}", flush=True)
            try:
                build_day(day, key, executor)
                consecutive_failures = 0
            except NationwideMissingError as error:
                failures[date_str] = str(error)
                log_failure(date_str, str(error))
                consecutive_failures = 0
                print(f"[전체 결측] {date_str}: {error} / 다음 날짜로 진행", flush=True)
                continue
            except APIStopError as error:
                failures[date_str] = str(error)
                log_failure(date_str, str(error))
                print(f"[안전 중지] {error}", flush=True)
                break
            except RuntimeError as error:
                # 기타 오류는 기존 안전장치에 따라 5일 연속 발생 시 중지합니다.
                failures[date_str] = str(error)
                log_failure(date_str, str(error))
                consecutive_failures += 1
                print(f"[실패 기록 후 다음 날짜로 진행] {date_str}: {error}", flush=True)
                if consecutive_failures >= MAX_CONSECUTIVE_FAILED_DAYS:
                    print(
                        f"[안전 중지] {consecutive_failures}일 연속 실패: "
                        "네트워크/API 이용 상태를 확인한 후 다시 실행하세요.",
                        flush=True,
                    )
                    break

    # 누락 날짜를 빠짐없이 파악합니다. 오류 날짜가 있으면 완료라고 표시하지 않습니다.
    verified_files = []
    incomplete = []
    for day in dates:
        date_str = day.strftime("%Y-%m-%d")
        path = DAILY_DIR / f"forecast_{date_str}.csv"
        ok, reason = check_daily_file(path, day)
        if ok:
            verified_files.append(path)
        else:
            incomplete.append({
                "date": date_str,
                "error": failures.get(date_str, reason),
            })

    incomplete_path = VALIDATION_DIR / (
        "missing_forecast_dates_test.csv" if TEST_MODE else "missing_forecast_dates.csv"
    )
    if incomplete:
        pd.DataFrame(incomplete).to_csv(incomplete_path, index=False, encoding="utf-8-sig")
        print(
            f"\n[미완료] 정상 수집: {len(verified_files)}/{len(dates)}일, "
            f"미수집/오류: {len(incomplete)}일",
            flush=True,
        )
        print(f"누락 날짜 목록: {incomplete_path}", flush=True)
        if verified_files:
            partial = pd.concat(
                (pd.read_csv(path, encoding="utf-8-sig")[COLUMNS] for path in verified_files),
                ignore_index=True,
            )
            partial_path = BASE_DIR / (
                "forecast_PARTIAL_test.csv" if TEST_MODE else "forecast_PARTIAL_2023_2025.csv"
            )
            tmp_path = partial_path.with_suffix(".csv.tmp")
            partial.to_csv(tmp_path, index=False, encoding="utf-8-sig")
            publish_combined(tmp_path, partial_path)
            print(f"현재까지 정상 자료만 합친 임시 CSV: {partial_path}", flush=True)
        print("빠진 날짜를 해결한 뒤 다시 실행하면 정상 파일은 건너뛰고 보충 수집합니다.", flush=True)
        return

    if incomplete_path.exists():
        incomplete_path.unlink()
    integrate(dates, TEST_MODE)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[사용자 중지] 이미 저장된 날짜별 CSV는 유지됩니다.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        # API 인증키나 URL이 포함될 수 있는 예외 원문은 되도록 생략합니다.
        message = str(error) if isinstance(error, RuntimeError) else f"{type(error).__name__} 오류"
        print(f"\n[중단] {message}", file=sys.stderr)
        print("이미 저장된 정상 CSV는 유지됩니다. 문제를 해결한 뒤 다시 실행하세요.", file=sys.stderr)
        sys.exit(1)