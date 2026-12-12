# 공식 연구 모델 F 웹 연동 (2026-12-13)

2025년 재현, 전날 18시 시점 가정. 공식 팀 연구의 F LightGBM을 재학습하지 않고 그대로 사용한다. 독립 D 및 E 모델을 공식 F로 표시하지 않는다.

- 공식 연구 기준: main 커밋 2e67521, src/train.py, src/build_table.py, outputs/tables/results.csv.
- F = C + 요일별·전체 과거 부족률, 15개 피처. 검증 AP 0.4471, 평가 AP 0.4466, 임계값 0.65.
- 활성 실행 경로: web_research/IMPORT_F_MODEL.bat → prepare_research.py → serve_research.py → ddareungi/index.html.
- 필요한 입력: F_LightGBM.joblib, final_table.parquet, pred_test.parquet, results.csv. 신뢰 가능한 공식 모델만 로드.
- 공식 평가 코호트를 그대로 사용하고 결측은 LightGBM에 전달한다. 정답은 평가/검증에만 사용한다. pred_test와 해당 날짜의 키·정답·점수를 대조하고 TreeSHAP 합을 확인한 뒤 JSON을 교체한다.
- 현재 공식 학습 모델·평가 원본 산출물 미확보로 실제 F 결과 일치 검증과 웹 실행 테스트는 보류. 기존 독립 D JSON은 활성 화면에서 거부한다.
- 실행 절차: [web_research/README_KO.md](../web_research/README_KO.md). 날짜는 가져오기 단계에서 선택한다. 실시간 미래 예측 및 웹 내 날짜 선택은 별도 작업.
- 기존 독립 재학습 src/rebuild_research.py, src/export_rebuild_replay.py, docs/rebuild_research.md와 해당 실험은 보존한다. 공식 연구와 평가 코호트가 다르므로 최종 웹에 사용하지 않는다.
- 원본 데이터, 생성 JSON, 학습 모델, API 키는 Git에 커밋하지 않는다. 공식 팀 main 학습 코드 자체는 수정하지 않았다.
