# 데이터 확인 기록

직접 내려받거나 만든 파일을 열어서 확인한 값만 적는다. 못 받은 건 "미확인 (사유)"로 적는다.
확인 기준일: 2026-12-13 (`data/` 폴더의 실제 파일을 pandas로 열어 확인)

## 1. 원본 데이터

| 데이터 | 출처 | 실제 기간 | 주요 컬럼 (실제 이름) | 결합 키 | 비고 |
|---|---|---|---|---|---|
| 따릉이 대여이력 | 서울 열린데이터광장 OA-15182 | 2023-01 ~ 2025-12 (연도별 ZIP 이름 기준; 내부 기간 미검증) | 미확인 (원본 CSV 헤더 미열람, 아래 참조) | 대여소ID + 날짜 (가공 키) | 연도별 원본 ZIP 3개 확인; 원본 행 수 미확인, 가공 결과는 2절 `lag_features` |
| 대여소별 시간 단위 재고 | 서울 열린데이터광장 | 2023-01 ~ 2025-12 | 원본 파일명·원본 행 수·실제 컬럼명 미확인 (원본 파일 미제공) | 대여소ID + 날짜 + 시각 | 정답(y)과 `stock17_d1` 생성에 사용 |
| 대여소 정보 | 서울 열린데이터광장 | 스냅샷 | 원본 파일명·원본 행 수·실제 컬럼명 미확인 (원본 파일 미제공) | 대여소ID | 가공 결과는 2절 `station_info` |
| 단기예보 | 기상청 단기예보 API | 2023-01-01 ~ 2025-12-31 대상 | `date, hour, forecast_issued_at, nx, ny, temperature, precipitation, rain_probability` | 격자(nx, ny) + 날짜 | 전날 17시 발표분만 수집 |
| 지상관측 ASOS (서울 108) | 기상자료개방포털 시간 자료 | 2023-01-01 01시 ~ 2025-12-31 00시 | `지점, 지점명, 일시, 기온(°C), 강수량(mm)` | 날짜 + 시각 | 2023 8,736행 / 2024 8,760행 / 2025 8,736행. 확장자는 .xls지만 탭 구분 텍스트(cp949). 강수 빈칸 = 0 |
| 특일 정보 | 공공데이터포털 15012690 (한국천문연구원) | 2022-01-01 ~ 2025-12-25 | `date, is_holiday, holiday_name, source` | 날짜 | 공휴일 75일 (2022: 19, 2023: 18, 2024: 19, 2025: 19) |

※ 계획서의 지하철 승하차(OA-12921)·역사마스터(OA-21232)는 최종 피처에 쓰지 않았다 (공개 지연으로 전날 18시 기준 사용이 어려움).

※ 재고·대여소 정보의 원본 파일 자체가 현재 확인 가능한 GitHub 저장소에 포함되어 있지 않아 파일명, 원본 행 수, 원본 헤더는 확인할 수 없다. 가공 파일(`target.parquet`, `station_info.parquet`)의 행 수·컬럼은 아래 2절에 따로 기록했으며 원본 정보로 대신하지 않았다.

### 따릉이 대여이력 원본 확인 (2026-12-13, 공유 Drive 파일 목록)

공유 폴더: https://drive.google.com/drive/folders/1kZ0knVwWj_IcC7m4ofZiNCwIUIHTNM5_

| 원본 ZIP 파일명 | Drive 파일 크기 (bytes) | 원본 거래 행 수 (헤더 제외) | 실제 CSV 컬럼명 |
|---|---:|---|---|
| [서울특별시 공공자전거 대여이력 정보_2023.zip](https://drive.google.com/file/d/12Q4Q7CDut4vY3JVZksvC0Fi_q6VAOQFX/view) | 2,104,571,539 | 미확인 | 미확인 |
| [서울특별시 공공자전거 대여이력 정보_2024.zip](https://drive.google.com/file/d/1zxxn39kQUj7hiKcOOjUrd2528OSYSkLV/view) | 2,068,679,477 | 미확인 | 미확인 |
| [서울특별시 공공자전거 대여이력 정보_2025.zip](https://drive.google.com/file/d/18r0TlfFzJuXoO8Deyky6zGLwQdO5ofyH/view) | 1,778,640,879 | 미확인 | 미확인 |

파일명·크기는 Drive 폴더 직접 조회로 확인했다. 총 5,951,891,895 bytes의 압축 원본은 이번 확인에서 내려받아 열지 못했으므로 내부 파일명, 헤더, 행 수, 기간의 완전성은 검증 전이다. 2절 lag_features의 행 수는 가공된 대여소×날짜 표의 행 수이며 원본 거래 건수가 아니다. 담당 팀원의 로컬 ZIP에서 CSV별 실제 헤더·행 수를 집계한 뒤 위 표를 채울 것. 인코딩(UTF-8 BOM 또는 CP949 등)과 헤더 유무를 확인하고, 중복 CSV 및 파싱 오류를 점검하며, 월별 파일의 합계를 연도별로 기록한다. 원본 거래 행 자체나 개인정보는 Git에 올리지 않는다.

## 2. 가공 파일 (`data/interim/`)

| 파일 | 행 수 | 기간 | 대여소 수 | 컬럼 |
|---|---|---|---|---|
| target.parquet | 2,848,940 | 2023-01-01 ~ 2025-12-31 | 2,934 | `station_id, date, stock07, min_stock, y, y_base1, y_trans` |
| lag_features.parquet | 3,001,186 | 2023-01-01 ~ 2025-12-31 | 3,211 | `station_id, date, rent_d1, rent_d7, stock17_d1, y_d7` |
| station_info.parquet | 3,211 | — | 3,211 | `station_id, docks, lat, lon, gu` |
| station_grid.parquet | 2,934 | — | 2,934 | `station_id, nx, ny` |
| forecast.parquet | 37,264 | 2023-01-01 ~ 2025-12-31 | 격자 34개 | `date, nx, ny, fcst_temp, fcst_rain, fcst_pop, base_time` |
| holidays.parquet | 75 | 2022-01-01 ~ 2025-12-25 | — | `date, is_holiday, holiday_name, source` |
| retention.parquet | 2,848,940 | 2023-01-01 ~ 2025-12-31 | 2,934 | `station_id, date, retention, rain_days` |

- 예보: `base_time`이 전부 1700 (결측 238행, 0.64%). 07·08·09·10시 값으로 기온은 평균, 강수량은 합, 강수확률은 최댓값 (`src/prepare_team_files.py`)
- 유지율: 결측 2.3%, 범위 0.185 ~ 0.805, 중앙값 0.449

## 3. 최종 표 (`data/processed/final_table.parquet`)

- 2,848,940행 (대여소 2,934곳 × 2023~2025), (station_id, date) 중복 0건
- 부족(y=1) 비율: 전체 11.9%, 2025 평가 기간 11.5%

## 4. 결합 키 일치율

정답 표(target, 2,848,940행)를 기준으로 왼쪽 결합 (`outputs/tables/merge_log.csv`).

| 결합 | 결합 키 | 결합 실패 비율 | 비고 |
|---|---|---|---|
| 정답 ↔ 대여소 정보 | station_id | 0% | 정답의 대여소 2,934곳이 모두 대여소 정보에 있음 |
| 정답 ↔ 격자 매핑 | station_id | 0% | |
| 정답 ↔ 예보 | nx + ny + date | 0.66% | 17시 발표분이 없는 날 (결측으로 둠) |
| 정답 ↔ 과거 이력 | station_id + date | 0.10% | |
| 정답 ↔ 유지율 | station_id + date | 1.28% | 과거 평일 자료가 부족한 초기 기간·신규 대여소 |
| 정답 ↔ 공휴일 | date | (94.9%) | 실패가 아님. 공휴일 표에 없는 날 = 평일로 채움 |
