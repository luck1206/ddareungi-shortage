# 따릉이 대여소별 출근시간 자전거 부족 위험 예측

날씨에 따른 출근 수요 유지율을 반영한 따릉이 대여소별 자전거 부족 위험 예측
머신러닝 팀프로젝트 1조 (송승현, 황재환, 임준호)

## 문제 정의
서울시설공단 배차 담당자가 새벽 사전 재배치 대상 대여소를 결정하도록, **전날 18시까지 알 수 있는 정보**(전날 17시 발표 예보, 과거 이력, 출근 수요 유지율)로 다음 날 출근 시간대(07~10시) 대여소별 자전거 부족 위험을 분류한다.

- 단위: 대여소 × 날짜 (2,934곳 × 2023~2025, 2,848,940행)
- 정답(y): **07시 재고 3대 이상 → 07~10시 중 2대 이하로 떨어짐** ("바닥남"). 부족 비율 11.9%
  - "07~10시 중 한 번이라도 2대 이하" 정의는 부족의 70.6%가 07시부터 이미 비어 있던 대여소라 쓰지 않았다.
- 분할: 2023 학습 / 2024 검증 (임계값·모델 선택) / 2025 평가

## 결과 (2025 평가, 부족 비율 11.5%)

| 모델 | 추가한 입력 | PR-AUC | F1 | 일별 Top-50 Precision |
|---|---|---|---|---|
| B0 과거 부족 빈도 (베이스라인) | — | 0.294 | 0.363 | 0.451 |
| A LightGBM | 달력·거치대·과거 대여·전날 17시 재고 | 0.331 | 0.380 | 0.404 |
| B LightGBM | + 전날 17시 예보 (기온·강수·강수확률) | 0.345 | 0.390 | 0.405 |
| C LightGBM | + 출근 수요 유지율 | 0.349 | 0.394 | 0.410 |
| D LightGBM | + 유지율 × 강수확률 | 0.348 | 0.393 | 0.407 |
| **F LightGBM (최종)** | C + 과거 부족 비율 (요일별·전체) | **0.447** | **0.462** | **0.538** |

- 전체 결과 (로지스틱 회귀·랜덤 포레스트 포함): `outputs/tables/results.csv`
- 최종 모델은 2024 검증 PR-AUC로 선택했다 (F 0.447, C 0.343).
- 누수 점검: `docs/leakage_check.md`. 과거 부족 비율은 한 달 전 정답까지만 써도 성능이 유지돼 누수 없음.
  단, 전날 대여량(`rent_d1`)은 전날 **하루 전체** 합계라 예측 시점(18시) 이후 대여가 섞인 누수가 있다.
  전전날 값으로 바꾸면 2025 PR-AUC 0.447 → 0.446, Top50 0.538 → 0.534 (`outputs/tables/extra_rent_leak.csv`). 공식 결과는 누수가 있는 채로 둠.
- 누수 없앤 F (전전날 대여량, 전전날까지 기준 유지율) + 하이퍼파라미터 12개 조합 × 확장 창 교차검증 3겹: 공식 설정이 12개 중 3위(평균 PR-AUC 0.4172 vs 최고 0.4176).
  2025 평가 PR-AUC 0.444(공식 설정) / 0.446(고른 설정) / 0.451(고른 설정, 2023~24 학습) (`outputs/tables/extra_cv_grid.csv`, `extra_clean_tuned.csv`)
- 단순 기준선(재고 + 과거 부족률 로지스틱) 평가 PR-AUC 0.379 / Top50 0.516, 예보를 뺀 F는 PR-AUC 0.420(Top50은 거의 같음), F가 B0보다 Top50이 나은 날 83%
- 같은 3피처를 LightGBM으로 학습하면 PR-AUC 0.388 / Top50 0.521 (알고리즘 효과 +0.009). 기준1(이미 빈 곳 포함)로 다시 채점하면 F 0.542 / 0.682, 기준1 이력 B0 0.668 / 0.941 (기준1은 늘 비는 대여소를 외우면 되는 쉬운 문제 → 기준2를 정답으로 고른 이유)
- Top50 재현율은 날짜별 재현율의 평균 (`src/evaluate.py` `topk_daily`)
- 보충 분석 (평일 분할, 07시 필터, 유지율 3분위, 부트스트랩, 지연 실험, 누수 점검, 유지율 제거, 자치구·월별 오류, 빠진 날짜, 단순 기준선, 예보 제거, 일별 분포, 알고리즘 차이 구간, 검증 Top50 기준 선택, 기준1 채점, 3피처 LightGBM): `python -m src.extra_analysis` → `outputs/tables/extra_*.csv`
- 해석: `outputs/figures/shap_*_F_LightGBM.png`, 우선순위표 `outputs/tables/priority_F_LightGBM_*.csv`

## 데이터
원본은 팀 구글드라이브 `ML팀프로젝트_data/`에 있다 (용량·라이선스 문제로 GitHub에 올리지 않음).
내려받아 `data/` 폴더에 같은 구조(raw / interim / processed)로 넣고 실행한다. 행 수·기간·결합 키 일치율은 `docs/data_check.md`.

| 데이터 | 출처 | 쓰는 곳 |
|---|---|---|
| 따릉이 대여이력 | 서울특별시 열린데이터광장 OA-15182 | 과거 대여량, 유지율 |
| 대여소별 시간 단위 재고 | 서울특별시 열린데이터광장 | 정답, 전날 17시 재고 |
| 따릉이 대여소 정보 | 서울특별시 열린데이터광장 | 거치대 수, 좌표 → 예보 격자 |
| 단기예보 | 기상청 단기예보 API (전날 17시 발표분) | 내일 날씨 피처 |
| 지상관측 ASOS (서울 108) | 기상청 기상자료개방포털 | 유지율의 과거 비 온 날 판단 |
| 특일 정보 | 한국천문연구원 (공공데이터포털 15012690) | 공휴일 |

## 실행 순서 (저장소 루트에서)
```
# (팀원 2) 정답·과거 이력 원본 생성: python src/main.py --output <폴더> [--daily-rentals <일별 대여 파일>]
#   → prepare_team_files가 읽는 target/history_features CSV. 팀 공유 드라이브에 결과가 있으면 생략 가능
python -m src.make_holidays          # 공휴일 → data/interim/holidays.parquet
python -m src.prepare_team_files     # 팀원 원본 → interim (정답, 과거 이력, 예보 집계)
python -m src.make_retention         # 유지율 → data/interim/retention.parquet
python -m src.build_table            # 결합 → data/processed/final_table.parquet
python -m src.baseline               # 베이스라인 B0, B1
python -m src.train                  # 실험 A~F × 모델 3개 → outputs/tables/results.csv
python -m src.shap_analysis          # SHAP 그림, 우선순위표
python -m src.extra_analysis         # 보충 분석 → outputs/tables/extra_*.csv
```
예보 수집은 `src/fetch_forecast.py`, `src/make_forecast.py`, 대여소 격자 변환은 `src/make_station_grid.py`, `src/finalize_station_grid.py` (API 키는 `.env`, 예시는 `.env.example`).
한글이 깨지면 `python -X utf8 -m ...`로 실행한다.

## 폴더 구조
```
config.py        팀 공통 설정 (숫자는 여기에만)
src/             데이터 처리·학습·평가 스크립트
outputs/         그래프(figures), 결과 표(tables)
docs/            데이터 확인 기록, 누수 점검표, AI 사용 기록
data/            (GitHub 제외) raw → interim → processed
```

## 담당
| 담당 | 역할 | 파일 |
|---|---|---|
| 송승현 | 예보 수집, 대여소 격자 변환, E 모델·웹 (브랜치 `extension-model-e`, `research-web-integration`) | src/fetch_forecast.py, make_forecast.py, forecast_team_check.py, make_station_grid.py, finalize_station_grid.py |
| 황재환 | 대여·재고 가공, 부족 비율 분석 | src/main.py |
| 임준호 | 결합, 유지율, 모델링, 평가, SHAP | src/build_table.py, make_retention.py, make_holidays.py, prepare_team_files.py, baseline.py, train.py, evaluate.py, shap_analysis.py |

## 작업 규칙
1. 작업 전 Pull, 끝나면 Commit → Push
2. 각자 맡은 파일만 수정 (`config.py`는 단톡방에 알리고 수정)
3. 데이터·API 키는 커밋하지 않기 (결과 표 `outputs/tables/*.csv`는 커밋)
4. AI를 쓰면 `docs/ai_log.md`에 기록

## 설치
```
pip install -r requirements.txt
```
