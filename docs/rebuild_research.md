# 독립 재학습 및 과거 평가 재현 (2026-12-10 KST)

이 결과는 기존 팀원의 모델을 확보한 것이 아니라 공유 자료로 새로 학습한 결과다. 기존 main 및 원본 파일은 변경하지 않았다. 기존 웹 14일 모델도 그대로 보존하며 별도의 연구 페이지에서 2025-12-31 평가를 재현한다.

## 실제 입력 자료
- 공유 Drive: https://drive.google.com/drive/folders/1PRy3L563zXwjDWG7KmuCmTL1_NIfTTjy
- history_features 시트: https://docs.google.com/spreadsheets/d/12jEYxMagWzug45vWASh4LuhAKn_qv3eFgh9aY94VnPg/edit — CSV 내보내기, 2,950,124행, 키 중복 0, 전날/7일 전 대여량 달력 대조 2,273,475건 일치.
- 재고 정답 ZIP: https://drive.google.com/file/d/1Ku7CwL84vITlenkx7BFMTbM_FcFQgD1K/view — results/station_day_labels.parquet 3,000,963행. new_10/old_10을 07~10시 최소값으로 전수 재계산하고 3개 연도 및 전체 집계 대조. 유효 라벨 2,938,134건 중 전환 339,320건.
- forecast.csv: https://drive.google.com/file/d/1eIxPZWbmA4cAp9v-qC5amFQDaZ7zXZjq/view — 전날 17시 예보 검증 후 37,026/37,264행.
- station_grid.csv: https://drive.google.com/file/d/1RhKyx8J1HcRF1t1RV-zVIGNSNmPJJvDM/view — 2,934 대여소. 반기별 메타데이터의 좌표에서 격자를 재계산하고 공유 격자와 비교, 19,131 스냅샷 행 중 2건 차이. 실제 날짜별 스냅샷 격자 사용.
- raw/forecast/실제 관측 데이터: ASOS 108 2023~2025 .xls (탭 구분 cp949). 08·09·10시 모두 있는 1,093일. 팀 관례로 강수량 공란=0; 이 관례의 원자료 품질 상태는 독립 검증하지 못했다.
- raw/holiday/holidays_2022_2025.csv: 같은 날짜 공휴일 중복은 날짜 집합으로 처리.
- raw/station: 2023~2025 반기별 대여소 .xlsx. v2 ZIP https://drive.google.com/file/d/1W6lPMnx3wiMn85jIsUaER2zFzSXG0ymn/view 에서 2022년 스냅샷 및 팀 기록 공개일 사용. 공개일은 공식 출처와 독립 검증하지 못했으며 공개일 다음 날부터 이용 가능하다는 보수적 기준, 대상일 전날까지만 연결. 2025-12 스냅샷은 학습에 사용하지 않음.
- 기존 C/D joblib, 기존 results.csv, 기존 최종 데이터셋은 여전히 미확보. 별도 v2 3클래스 모델을 사용하지 않았다.

## 방법 및 결과
GitHub train.py의 A-D 피처, 로지스틱 회귀 및 LightGBM 설정을 그대로 사용. 동일한 완전 입력 집단(공통 결측 제외)으로 비교하므로 기존 팀 평가와 동일하지 않다. 라벨은 기준2, 유지율은 과거 ASOS 1mm 이상 평일/맑은 평일 대여 평균 비율, K=10 수축, 목표일보다 앞선 자료만 이용. 예보 기온 평균, 강수량 합, POP 최대. 2023 학습 633,182 / 2024 검증 606,056 / 2025 평가 712,539행. 결측 등 986,357행 제외(33.6%), 선택 편향 가능성. 원시 대여 거래를 다시 집계하지 않았으므로 history_features의 출근 시간 정의와 공개 지연은 팀 자료에 의존. 재고 정답의 시간대 관측 최솟값은 정각 실시간 재고와 다를 수 있다.

| 모델 | 2024 AP | 2025 AP | 2025 F1 | 2025 Top50 P |
|---|---:|---:|---:|---:|
| A 로지스틱 | .341078 | .353632 | .409585 | .412536 |
| B 로지스틱 | .351523 | .364491 | .415970 | .412821 |
| C 로지스틱 | .352245 | .365369 | .416539 | .413846 |
| D 로지스틱 | .352195 | .365339 | .416561 | .413846 |
| A LightGBM | .377568 | .381717 | .424726 | .449345 |
| B LightGBM | .395667 | .399542 | .433875 | .452194 |
| C LightGBM | .380609 | .384543 | .420216 | .437037 |
| D LightGBM | .385871 | .388744 | .422964 | .440456 |

2024 AP 전체 최고 B LightGBM, 유지율을 사용한 C/D 중 최고 D LightGBM. D를 유지율 시연 후보로 선택(임계값 0.55, 2024 F1 최대). B보다 우수하다고 주장하지 않는다. 랜덤포레스트 및 베이스라인 재학습/재평가는 이번 실행에 포함하지 않았다. 다른 알고리즘의 학습 옵션은 존재한다. 클래스 가중치로 인해 score를 보정된 확률로 해석하지 않는다.

## 재현 명령
Python 3.13.5, numpy 2.3.5, pandas 2.2.3, sklearn 1.8.0, lightgbm 4.6.0, joblib 1.5.3에서 수행. 사용자의 Windows 환경은 별도로 설치/호환성 확인 필요. 모델 텍스트 파일은 Python pickle보다 이식성이 좋다. 신뢰 가능한 joblib만 로드할 것.

원본 파일은 GitHub에 커밋하지 않으며, 아래 경로는 로컬 준비 예시다. 먼저 history_features 시트를 CSV로 내보내고 재고 정답 ZIP의 results/station_day_labels.parquet를 추출한다. ASOS와 대여소 자료는 각 폴더에 모은다.
```powershell
python -m src.rebuild_research --history input/history_features.csv --labels input/station_day_labels.parquet --forecast input/forecast.csv --grid input/station_grid.csv --holidays input/holidays_2022_2025.csv --observations input/asos --stations input/stations --v2zip input/seoul_bike_ml_v2_results.zip --output data/research_rebuild_new --algorithms LightGBM 로지스틱
```
현재 실행 환경에서 PyArrow를 설치할 수 없어 해당 Parquet의 필요한 열을 제한적인 로컬 디코더로 CSV 변환하고 팀 집계와 전수 라벨 식을 대조했다. 저장소 재현 코드는 일반 pandas.read_parquet와 PyArrow를 사용하도록 제공한다. 본 실행은 확인한 CSV를 --labels에 지정해 수행했다. 기존 출력 폴더에는 덮어쓰지 않는다.
```powershell
python -m src.export_rebuild_replay --run data/research_rebuild_new --web-root "C:\path\ddareungi-final"
```
기존 웹 ZIP의 새로운 압축 해제본을 지정. START_RESEARCH.bat 또는 python serve_research.py로 연구 페이지 실행. 이 서버는 표준 라이브러리만 사용하는 loopback 정적 서버, 기존 14일 동적 예측 서버는 아님.

## 실행 검증
2025-12-31의 2,217개 대여소 점수 생성, 실제 전환 252곳, 상위 50 적중 21곳(42%). joblib와 Booster 텍스트 모델 예측 일치(절대 허용오차 1e-12). TreeSHAP 로그오즈 합 검증 통과. HTML/JSON/경계 파일 HTTP 200, JS 문법 검사, 브라우저 DOM 테스트(실제 JSON과 경계를 주입해 지도 핀 2,217, 상위 50 목록, 8개 지표, 검색 및 선택, SHAP 표시 검증). 브라우저의 localhost 직접 접근은 실행환경 정책으로 차단돼 네트워크와 DOM 테스트를 별도 수행했다. Windows 배치 더블클릭 자체는 미검증.

원시 데이터, 학습 모델, CSV, API 키는 저장소의 기존 자료 공유 정책에 따라 Git에 올리지 않았다. 실제 산출물은 별도 전달. 실시간 2026 예보/대여/재고를 수집하지 않았으므로 과거 평가 화면을 실시간 예측으로 표시하지 않는다.

AI 사용 기록: 자료 탐색, 검증, 재학습 코드 및 웹 재현 페이지 작성, 실행, 결과 검토에 ChatGPT를 사용함. 팀 검토 전 main에 병합하지 않음.
