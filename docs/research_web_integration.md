# 연구 모델 웹 연동 (초안)
기존 웹 ZIP ddareungi-final(1).zip의 디자인/모델은 변경하지 않는다. 별도 /research.html에서 연구 모델 결과를 보여준다. 실시간 API나 지도 통합은 아직 미구현. 기존 웹의 14일 예측은 별도 모델이다.

## 자료 확보 현황 (2026-12-10 KST)
팀 공유 Drive: https://drive.google.com/drive/folders/1PRy3L563zXwjDWG7KmuCmTL1_NIfTTjy
- interim/forecast.csv: 37,264 행, 238 행(7일×34격자) 날씨 및 발표시각 결측. 원본 보존.
- interim/station_grid.csv: 2,934 행, 대여소별 격자.
- raw/holiday/holidays_2022_2025.csv: 확보.
- raw/forecast/실제 관측 데이터: 2023~2025 ASOS .xls 확보.
- 팀원2 재고정답 정의비교 ZIP 확보. 기존 최종 target/lag_features와 동일하다고 가정하지 않는다.
- seoul_bike_ml_v2_results.zip 확보: 3클래스 LightGBM 별도 실험, C/D와 다르므로 사용하지 않음.
- results.csv, C/D joblib, final_table.parquet, retention.parquet, lag_features.parquet: 미확보. 일별 대여 집계 링크 404. 원시 대여 ZIP은 연도당 약 1.8~2.1GB. 재학습 안 함.
- API 키, 원본 데이터, 학습 모델은 Git에 커밋하지 않는다.

## 준비 및 실행
Python 3.11 전용 가상환경 권장. 팀 학습 환경의 라이브러리 버전을 우선 사용. NumPy 1.x 바이너리 호환 오류를 예방하려면 numpy==1.26.4와 호환되는 패키지 조합 사용. Windows tzdata 필요.
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "numpy==1.26.4" tzdata joblib
```
기존 웹 ZIP은 별도 폴더에 압축 해제한다. 연구용 최종 모델을 2024 검증 결과로 선택한다(2025 테스트로 재선택하지 않음). results.csv는 2025 성능과 2024에서 고른 임계값을 포함하지만 모델 선정 근거는 별도 필요.

### 과거 평가일 재현
아래 C LightGBM은 명령어 예시일 뿐 최종 선정 모델이 아니다. 실제 검증 완료 모델의 이름 및 날짜로 대체한다.
```powershell
.\.venv\Scripts\python.exe -m src.research_web --date 2025-12-31 --experiment C --algorithm LightGBM --model data/processed/models/C_LightGBM.joblib --results outputs/tables/results.csv --table data/processed/final_table.parquet --web-root "C:\path\ddareungi-final" --shap
```
기존 웹 서버를 해당 웹 폴더에서 실행 후 http://localhost:3000/research.html 접속. 원본 지도는 그대로 유지. 상위 50 위험점수, 유지율, 날씨, 분류, 모델 성능 및 선택적 SHAP을 제공한다. 가중 분류 점수는 보정된 확률로 해석하지 않는다. 재현용 최종 표는 전날 예보 날짜가 이미 팀 전처리로 검증됐다는 전제이며 base_time만으로 원본 발표일을 증명할 수 없다.

### 신규 대상일 스냅샷
`--mode snapshot`을 사용하고 `--table` 대신 `--station-info`, `--station-grid`, `--forecast`, `--lags`, `--retention`, `--holidays`, `--asof "YYYY-MM-DD 18:00:00"`를 지정한다. asof는 대상일 전날. 각 입력은 CSV 또는 Parquet. 대여소 정보는 station_id,docks,lat,lon,gu. 격자는 station_id,nx,ny. 예보는 원본 wide forecast.csv와 동일한 컬럼 (발표시각 포함). 과거 이력은 station_id,date,rent_d1,rent_d7,y_d7,stock17_d1. 유지율은 station_id,date,retention. 공휴일은 date,is_holiday (0/1). 날짜는 목표일; 이력과 유지율은 D-1 이전까지의 자료로 사전에 계산하고 최신 정보의 공개시각을 검증해야 한다. 공휴일 원본은 isHoliday=Y를 is_holiday=1로 변환해야 함. 스냅샷의 실제 공개시각은 코드가 독립 검증하지 못한다. 예보는 전날 17시만, 기온 평균/강수량 합/POP 최대. 14일 예측은 지원하지 않음.

### 안전 및 한계
- 팀에서 직접 생성한 신뢰 가능한 joblib만 로드할 것(역직렬화는 코드 실행 가능).
- 입력 변수 이름/순서 및 이진 클래스, 중복 키, 결측, 예보 시각과 범위를 검사한다.
- 결측 입력 행은 제외하는 보수적 운영 정책으로, 기존 학습 코드의 결측 허용 방식과 달라 동일한 평가 성능을 보장하지 않는다.
- 실제 모델/자료 없이는 실행 완료나 성능 향상을 주장하지 않는다.
- 원래 지도와 위험 순위의 통합, 최신 기상청 API 수집과 따릉이 일별 대여/재고 갱신은 후속 작업.
- 실제 데이터와 모델 검증 및 팀 코드 리뷰 후 main에 병합.
