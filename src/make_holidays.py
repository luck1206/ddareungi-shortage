"""
공휴일 표 만들기: 공공데이터포털 특일 정보 API (한국천문연구원, 15012690)
결과: data/interim/holidays.parquet  (date, is_holiday, holiday_name, source)
실행 (저장소 루트에서): python -m src.make_holidays

키 문제를 스스로 진단한다.
  - http / https 둘 다 시도
  - .env에 Encoding 키를 넣었든 Decoding 키를 넣었든 둘 다 시도
  - 실패하면 서버가 보낸 오류 메시지를 키를 가린 채로 보여 준다
API가 끝내 안 되면 --fallback 옵션으로 python 'holidays' 라이브러리를 임시로 쓸 수 있다
(source 컬럼에 'holidays_lib'로 표시되므로, 최종 분석 전에는 API 결과로 다시 만들 것).
"""
import os
import sys
import time
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

YEARS = range(2022, 2026)
URLS = [
    "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService/getRestDeInfo",
    "http://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService/getRestDeInfo",
]

load_dotenv(ROOT / ".env")
RAW_KEY = (os.getenv("HOLIDAY_API_KEY") or "").strip().strip('"').strip("'")


def mask(text):
    """출력에서 키를 가린다."""
    for k in {RAW_KEY, unquote(RAW_KEY)}:
        if k:
            text = text.replace(k, "***")
    return text


def call(url, key, year, month):
    params = {"ServiceKey": key, "solYear": year, "solMonth": f"{month:02d}",
              "_type": "json", "numOfRows": 50}
    tries = 6
    for attempt in range(tries):
        wait = 3 * (attempt + 1)          # 3, 6, 9, ... 초씩 늘려 가며 재시도
        try:
            r = requests.get(url, params=params, timeout=15)
        except requests.RequestException as e:
            if attempt == tries - 1:
                return None, f"연결 실패: {mask(str(e))}"
            time.sleep(wait)
            continue
        if r.status_code == 200:
            try:
                body = r.json()["response"]["body"]
                return body, None
            except (ValueError, KeyError):
                if attempt == tries - 1:
                    return None, f"JSON 아님: {mask(r.text[:300])}"
                time.sleep(wait)
                continue
        if attempt == tries - 1:
            return None, f"HTTP {r.status_code}: {mask(r.text[:300])}"
        print(f"    {year}-{month:02d} 서버 오류(HTTP {r.status_code}), {wait}초 뒤 재시도 ({attempt + 1}/{tries - 1})")
        time.sleep(wait)
    return None, "알 수 없는 오류"


def find_working_setup():
    """첫 달 하나로 (주소, 키 형태) 조합 중 되는 것을 찾는다."""
    keys = [("그대로", RAW_KEY)]
    if unquote(RAW_KEY) != RAW_KEY:
        keys.append(("디코딩", unquote(RAW_KEY)))
    errors = []
    for url in URLS:
        for name, key in keys:
            body, err = call(url, key, YEARS[0], 1)
            if body is not None:
                print(f"  연결 성공: {url.split(':')[0]} / 키 {name}")
                return url, key
            errors.append(f"  - {url.split(':')[0]} / 키 {name}: {err}")
    print("API 연결 실패. 시도 결과:")
    print("\n".join(errors))
    print(
        "\n확인할 것:\n"
        "  1) 공공데이터포털 마이페이지 → 활용신청 현황에서 '특일 정보'가 승인 상태인지\n"
        "  2) 승인 직후라면 1~2시간 뒤 다시 실행\n"
        "  3) .env의 HOLIDAY_API_KEY에 '일반 인증키(Decoding)'를 넣었는지\n"
        "  4) 포털의 '미리보기'로 같은 요청이 되는지\n"
        "급하면: python -m src.make_holidays --fallback  (임시, 최종 전에 API로 재생성)"
    )
    return None, None


def from_api():
    if not RAW_KEY:
        sys.exit(".env에 HOLIDAY_API_KEY가 없습니다.")
    url, key = find_working_setup()
    if url is None:
        sys.exit(1)
    rows = []
    for y in YEARS:
        for m in range(1, 13):
            body, err = call(url, key, y, m)
            if body is None:
                sys.exit(f"{y}-{m:02d} 실패: {err}")
            items = body.get("items") or {}
            item = items.get("item", []) if isinstance(items, dict) else []
            if isinstance(item, dict):   # 그달 공휴일이 1개면 dict로 옴
                item = [item]
            rows += item
            time.sleep(0.1)
        print(f"  {y}년 누적 {len(rows)}건")
    df = pd.DataFrame(rows)
    df = df[df["isHoliday"] == "Y"]
    return pd.DataFrame({
        "date": pd.to_datetime(df["locdate"].astype(str), format="%Y%m%d"),
        "holiday_name": df["dateName"].values,
        "source": "data.go.kr_15012690",
    })


def from_library():
    try:
        import holidays
    except ImportError:
        sys.exit("pip install holidays 후 다시 실행하세요.")
    kr = holidays.KR(years=list(YEARS))
    print("  ※ 임시로 holidays 라이브러리 사용 (최종 분석 전 API로 재생성할 것)")
    return pd.DataFrame({
        "date": pd.to_datetime(list(kr.keys())),
        "holiday_name": list(kr.values()),
        "source": "holidays_lib",
    })


def main():
    df = from_library() if "--fallback" in sys.argv else from_api()
    df = (df.assign(is_holiday=1)
            .drop_duplicates("date")
            .sort_values("date")[["date", "is_holiday", "holiday_name", "source"]])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    out = ROOT / config.INTERIM / "holidays.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"\n저장: {out}  ({len(df)}행, 출처: {df['source'].iloc[0]})")
    print(df.groupby(df["date"].str[:4]).size().rename("연도별 공휴일 수").to_string())


if __name__ == "__main__":
    main()
