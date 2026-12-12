# 따릉이 연구 웹 — 공식 F LightGBM 연동판

**2025년 재현, 전날 18시 시점 가정**. 2026년 실시간 예측이 아니다. 기존 지도·검색·후보 선택·CSV·SHAP UI를 유지하며, 공식 연구와 동일한 F 모델만 사용한다. 기존 독립 재학습 D와 확장 E는 별도 연구 기록이며 이 화면의 모델로 대체하지 않는다.

## 준비 및 실행 (Windows)

팀원이 실제 학습한 신뢰 가능한 파일을 아래처럼 복사한다. 원본 파일은 Git에 커밋하지 않는다.

```
web_research/
  inputs/
    F_LightGBM.joblib
    final_table.parquet
    pred_test.parquet
    results.csv
  IMPORT_F_MODEL.bat
  START_RESEARCH.bat
```

- 모델: main 학습 산출물 data/processed/models/F_LightGBM.joblib (model, features).
- 최종 표와 예측표: data/processed/final_table.parquet 및 pred_test.parquet.
- 성능표: main의 outputs/tables/results.csv (2026-12-13 공식 결과).
- 학습 환경의 Python, LightGBM, scikit-learn, pandas, joblib 버전을 우선 맞춘다. requirements.txt는 기본 설치용이며 공식 학습 환경의 버전이 확인되면 동일하게 맞춘다.

IMPORT_F_MODEL.bat을 실행하고 2025-MM-DD 날짜를 입력한다. 다른 날짜를 재현하려면 다시 가져오기 명령을 실행한다. START_RESEARCH.bat은 마지막 정상 생성된 날짜를 표시한다. 아직 웹 내부의 다중 날짜 선택은 구현하지 않았다.

직접 실행(저장소 루트 기준):

```powershell
cd web_research
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_research.py --date 2025-07-16 --model inputs/F_LightGBM.joblib --table inputs/final_table.parquet --pred inputs/pred_test.parquet --results inputs/results.csv
.\.venv\Scripts\python.exe serve_research.py
```

## 공식 연구 결과 및 검사

공식 기준 커밋: https://github.com/luck1206/ddareungi-shortage/commit/2e67521ad08ed7a6a7abdbc3b6e8a9b19aa70075

F는 C + short_rate_dow, short_rate_all (15개 피처), 2023 학습/2024 검증/2025 평가. 검증 AP 0.4470973, 평가 AP 0.4466355, F1 0.4617343, 일별 Top50 Precision 0.5381564, 임계값 0.65. 실제 scores는 보정된 발생 확률로 해석하지 않는다.

공식 모델의 피처 순서·클래스·학습 설정·성능표·평가일·중복 키와 pred_test의 동일 날짜 정답 및 예측 점수를 확인한다. 결측 입력은 공식 LightGBM 방식 그대로 처리(완전 사례만 선별하지 않음). SHAP 합이 원점수와 맞는지 검사하고, 일치해야 research.json을 원자적으로 저장한다. 좌표가 없는 대여소는 목록에 유지한다. 공식 final_table에는 대여소 이름이 필수 컬럼이 아니므로 실제 이름을 확보할 때까지 번호로 표시한다. 모델·데이터·성능표 SHA-256을 기록하되 학습 진위 자체를 독립 증명하는 것은 아니다.

## 현재 한계

공식 joblib, final_table, pred_test 미확보. 코드와 성능표는 확인했으나 실제 F 재추론/웹 실행 일치 검증은 아직 수행하지 못했다. 준비되지 않았거나 이전 D JSON이면 예측·SHAP은 표시하지 않는다. 성능표만 공식 GitHub 기록으로 표시한다. 실제 예보 발표일·대여량 공개시각은 원본 자료로 추가 검증해야 한다. API 키 및 원본 대여 거래를 커밋하지 않는다.

이전 D 독립 실험의 코드 및 문서는 역사적 비교 자료이며 공식 F 웹에는 사용하지 않는다. IMPORT_D_MODEL.bat은 사용 중단 안내만 제공한다.
