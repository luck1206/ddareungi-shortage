# GitHub용 실행 안내 — 공식 F 웹 v3
첨부된 `ddareungi_F_web_v3_verified(1).zip`의 코드 및 실행에 필요한 참조 자료를 별도 폴더에 보존한 스냅샷입니다. 기존 `web_research/` 시연 코드와 연구용 main 브랜치는 수정하지 않습니다. v4 또는 별도 배포된 로드 패치는 이 스냅샷에 합치지 않았습니다.

## 연구 방식
2023년 학습 → 2024년 검증 및 모델/임계값 선택 → 2025년 평가. 공식 F LightGBM(15개 입력 변수, 임계값 0.65)을 재학습하지 않고 사용합니다. 2025년 당시 전날 18시 기준의 예측을 재현하며, 대상일 정답은 예측 입력에 포함하지 않습니다. 예측과 실제 결과 공개를 분리합니다.

## GitHub에서 내려받은 경우
ZIP 배포본의 안내 문서에는 세 공식 파일이 포함되어 있다고 적혀 있지만, **GitHub에는 아래 파일을 포함하지 않습니다.** 신뢰 가능한 팀 원본 파일을 별도로 받아 이 폴더의 `inputs/`에 복사하세요.
- F_LightGBM.joblib
- final_table.parquet
- pred_test.parquet

대용량 모델/Parquet, 가상환경, API 키, 로컬 실행 산출물 `validation_report.json`은 커밋하지 않습니다. 기존 ZIP에 있던 `v3_ui_verification.json`과 `TEST_REPORT.md`는 당시 검증 기록입니다. 이번 소스 커밋에서 전수 재추론을 수행했다는 뜻이 아닙니다.

## Windows 실행 (PowerShell)
아래는 이전 사용자 PC에서 v3 호환성 오류 해결에 사용한 버전 조합입니다. 모델 학습 환경의 정확한 버전이 제공되면 해당 환경을 우선합니다.

```powershell
cd web_research/f_replay_v3
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4 pandas==2.3.3 joblib==1.6.0 scikit-learn==1.6.1 lightgbm==4.6.0 pyarrow==14.0.1
.\.venv\Scripts\python.exe RUN_F_REPLAY.py
```

터미널의 실제 접속 주소를 브라우저에서 엽니다(기본 http://127.0.0.1:8877/f-replay/). 기본 Python 대신 위 가상환경 Python으로 실행하세요. 상세 기능과 기존 테스트 결과는 README_KO.md와 TEST_REPORT.md를 참고하세요.
