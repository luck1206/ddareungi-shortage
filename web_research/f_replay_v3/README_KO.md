# 출근길 따릉이 부족 위험 예측 — 공식 F 전용 시연 프로그램

**2025년 재현, 전날 18시 시점 가정. 실시간 미래 예측 아님.**

기존 `ddareungi_E_D_web_VSCode(3).zip`의 초록색 UI, 자전거 배너, 서울 경계 지도, 위성/일반지도, 검색, 필터, 후보 선택 및 CSV 디자인을 기반으로 새로 구현한 별도 사본입니다. 기존 D/E 파일은 수정하지 않았고 이 패키지에 포함하지 않았습니다. 공식 F 모델만 허용하며 E 모델로 대체하지 않습니다.

## v3: 예측과 평가를 분리한 시연
v3는 이전 D/E 및 F v2 프로그램과의 주소 혼동을 방지하기 위해 기본 포트 8877 및 `/f-replay/` 경로를 사용합니다. 포트가 이미 사용 중이면 빈 포트를 배정하고 터미널에 실제 주소를 출력한다. 이전 서버를 종료하거나 기존 브라우저 탭을 닫고, 반드시 새 실행에서 출력된 주소로 접속한다. 제목에 `F LightGBM · 2025 평가 재현 · v3`가 나타나는지 확인한다. HTML/JS 캐시 방지 및 서버 식별자 검사를 추가했다. 사용자 PC의 실제 포트 점유 상황은 확인하지 못했다.

### 연구 및 시연 원칙

- 2023년: 모델 학습(train). 2024년: 후보 모델 선택 및 임계값 선정(validation). 2025년: 최종 평가(test). 기존 2023년 학습 F 모델을 그대로 쓰며 2023·2024년 통합 재학습 또는 2025년 재학습은 하지 않습니다.
- 2025년의 실제 부족 여부를 모르는 시점을 재현합니다. 목표일 D 전날 18시 기준으로 알 수 있다고 가정한 15개 피처만 모델에 전달합니다. 이전 2025년 날짜의 실제 이력은 이후 날짜의 피처 계산에 사용될 수 있습니다. D일 정답은 입력에 포함되지 않습니다.
- 날짜 선택 → `F 모델 예측 실행` → 위험 지도·재배치 후보·SHAP 확인 → `실제 결과 확인` 순서로 시연합니다. 날짜 변경 및 재예측 시 이전 평가 화면이 초기화됩니다. 공식 전체 연구 지표는 별도 버튼으로 확인합니다.
- 예측 API는 정답과 적중 수를 보내지 않습니다. 서버 내부에서는 모델의 추론 결과와 저장된 공식 점수 및 정답 일치 여부를 검사합니다. 예측 성공 후 별도의 평가 API가 실제 정답, 혼동행렬, 일별 AP/F1/Precision/Recall, Top50 지표를 제공합니다. 이는 실시간 미래 예측이나 보안상 정답 접근을 차단하는 시험 시스템이 아니라 로컬 시연입니다.

## 1. 실행하기 (공식 파일 포함)
1. ZIP을 새 폴더에 **전체 압축 해제**합니다.
2. VS Code에서 `ddareungi_F_web_v3` 폴더를 열고 `RUN_F_REPLAY.py`를 선택합니다.
3. Python 3.10 이상 인터프리터를 선택하고 오른쪽 위 Run Python File(▶)을 누릅니다. 또는 터미널에서:

```powershell
python RUN_F_REPLAY.py
```

브라우저가 자동 실행됩니다. 열리지 않으면 터미널에 표시되는 `http://127.0.0.1:8877/f-replay/` (포트가 다르면 표시된 주소)를 **브라우저 주소창**에 입력합니다. 종료는 터미널 Ctrl+C. `START_F_WEB.bat`도 보조 실행 방법으로 제공합니다. BAT는 Windows에서 아직 직접 테스트하지 않았습니다.

첫 화면은 예측 대기 상태입니다. 공식 연구 결과 보기 버튼을 누르면 공식 연구 성능표, 전역 SHAP 중요도, 2025-07-16 공식 저장 Top50 기록을 별도로 확인할 수 있습니다. **모델 연결 전에는 위험 지도에 가짜 대여소를 표시하거나 새로운 예측 점수·개별 SHAP을 생성하지 않습니다.** 날짜 변경은 가능하지만 공식 산출물이 없으면 예측 불가로 안내합니다.

## 2. 실제 공식 F 모델 연결

이번 전체 ZIP은 팀원이 제공한 공식 파일 세 개를 아래 위치에 포함합니다. 별도 다운로드나 복사가 필요하지 않습니다.

```text
ddareungi_F_web_v3/
├── main.py
├── server.py
├── f_replay.py
├── verify_f.py
├── requirements.txt
├── inputs/
│   ├── F_LightGBM.joblib
│   ├── final_table.parquet
│   └── pred_test.parquet
├── reference/
│   ├── results.csv
│   ├── priority_2025-07-16.csv
│   └── shap_importance.csv
└── ddareungi/
    ├── index.html
    ├── app.js
    ├── style.css
    └── seoul-boundary.json
```

`reference/results.csv`는 GitHub 공식 결과표에서 화면에 필요한 7개 열만 추출한 기록입니다. 나머지 두 reference CSV 역시 공식 저장 결과에서 필요한 컬럼을 추출한 기록입니다. 사용자 입력이나 공식 모델을 대신하는 파일이 아닙니다.

PowerShell/VS Code에서 동일 Python 환경에 라이브러리를 설치합니다.

```powershell
python -m pip install -r requirements.txt
python RUN_F_REPLAY.py
```

팀원이 제공한 실제 학습 당시 Python·LightGBM·scikit-learn·pandas·joblib 버전을 우선 맞춰야 합니다. joblib 파일은 역직렬화 시 코드 실행 가능성이 있으므로 반드시 팀의 신뢰 가능한 공식 파일만 사용하세요. 입력 파일은 Git에 업로드하지 않습니다.

세 파일이 연결되면 브라우저에서 **2025년 1월 1일~12월 31일** 중 평가 대상일을 선택하고 F 모델 예측 실행을 누릅니다. 2025년 7월 16일이 기본 날짜입니다. 2025년 1월 2·9·10일, 9월 2일, 10월 2일, 11월 2일, 12월 2일은 공식 평가 행이 없으므로 예측하지 않습니다. 처음 연결 시 2025년 공식 입력과 예측표를 메모리에 로드하고 키·정답을 대조합니다. 파일 크기와 PC 메모리에 따라 시간이 걸릴 수 있습니다. 정상 결과는 날짜별로 최대 3개 메모리 캐시를 사용하고, 입력 파일이 변경되면 다시 읽습니다.

대여소 이름은 최종 표에 있는 경우 사용합니다. 없으면 `대여소 {번호}`로 표시합니다. 팀이 검증한 대여소 이름 매핑을 `inputs/station_names.csv` (`station_id,station_name`, 고유 키)로 선택 제공하면 이름 검색을 지원합니다. 위치는 공식 최종 표의 좌표를 그대로 사용하며 좌표가 없거나 서울 범위 밖이면 목록에는 유지하고 지도 핀을 만들지 않습니다. 외부 지도 타일 없이 서울 경계를 표시하며, 위성지도/일반지도는 인터넷 연결이 필요합니다.

## 3. 연구·웹 일치 검증

- 15개 피처의 이름·순서, 이진 클래스, 공식 F LightGBM 설정을 검증합니다.
- 공식 평가표는 2025년 994,511행이어야 합니다. 날짜·대여소·정답을 입력 표와 대조합니다.
- 날짜별 `predict_proba`로 새로 계산한 점수를 공식 `pred_test.parquet`의 `F_LightGBM` 열과 비교합니다(절대오차 ≤ 1e-10). 분류 임계값 0.65를 사용하며 분류 결과도 비교합니다.
- 정상 점수에서 LightGBM TreeSHAP을 계산하여 기준 로그오즈 + 모든 기여도의 합 = 모델 원점수인지 검사합니다. 예측 순위는 위험 점수 내림차순(동점 시 공식 입력 순서)입니다. 7월 16일은 공식 저장 Top50의 순위·정답·소수점 3자리 점수와도 대조합니다.
- 결측 피처는 공식 LightGBM의 결측 처리에 맡깁니다. 결측 행을 임의 제거하거나 0으로 치환하지 않습니다. 정답은 평가에만 사용합니다.
- 날짜 또는 점수 검증에 실패하면 그 날짜의 예측·지도 핀·SHAP을 표시하지 않습니다. 원본 파일은 읽기 전용으로 사용합니다.

전수 검증:

```powershell
python verify_f.py
```

2025년 전체 평가 행의 점수·분류와 PR-AUC, F1, Precision, Recall, 일별 Top50 Precision/Recall, 혼동행렬을 공식 기록과 대조합니다. 모든 검사를 통과하면 `validation_report.json`을 원자적으로 저장합니다. 실패 시 새 결과 보고서를 만들지 않습니다(기존 정상 보고서가 있더라도 이번 실행 성공을 의미하지 않음). 파일 SHA-256을 기록하지만 팀 학습 진위 자체를 독립 증명하는 것은 아닙니다. 검증 데이터 없이 PASS라고 표시하지 않습니다.

## 4. 공식 연구 출처 및 한계

- 공식 연구 기준: https://github.com/luck1206/ddareungi-shortage/commit/2e67521ad08ed7a6a7abdbc3b6e8a9b19aa70075
- 학습 코드: https://github.com/luck1206/ddareungi-shortage/blob/main/src/train.py
- 기존 F 웹 어댑터: https://github.com/luck1206/ddareungi-shortage/blob/research-web-integration/web_research/prepare_research.py
- 결과표: https://github.com/luck1206/ddareungi-shortage/blob/main/outputs/tables/results.csv
- Top50: https://github.com/luck1206/ddareungi-shortage/blob/main/outputs/tables/priority_F_LightGBM_2025-07-16.csv
- SHAP: https://github.com/luck1206/ddareungi-shortage/blob/main/outputs/tables/shap_importance_F_LightGBM.csv

공식 F는 C + 요일별·전체 과거 부족률, 15개 피처. 2023 학습 / 2024 검증 / 2025 평가. 검증 AP 0.4471, 평가 AP 0.4466, F1 0.4617, Top50 정밀도 53.82%. 위험 점수는 보정된 발생 확률이 아닙니다. 7월 16일 저장 Top50 기록은 33/50 적중이며 전체 기간 평균과 다릅니다. 시연은 전날 18시 시점 가정이며 실제 공개 지연, 정확한 기상예보 발표 날짜 및 원본 대여 집계 시간은 원본 자료로 추가 검증해야 합니다.

기존 검증본의 `validation_report.json`은 공식 입력 994,511행/358일 전수 검증 기록입니다(최대 오차 2.22e-16, 불일치 0건). v3는 동일 모델 및 데이터 SHA-256을 확인했고, 기존 점수 산출/전수 검사 로직을 변경하지 않았습니다. 이번 v3에서는 실제 공식 모델로 7월 16일과 12월 31일을 다시 추론하여 예측·평가 API 및 7월 16일 UI를 검사했습니다. 별도 `v3_ui_verification.json`과 `TEST_REPORT.md`를 참조하세요. 이전 검증 때와 마찬가지로 검증 환경에 pyarrow가 없어서 기존 독립 판독으로 확보한 실제 Parquet 데이터를 메모리에서 사용했습니다. Windows에서의 pyarrow 로드 및 자동 실행은 사용자가 확인해야 합니다. 본 패키지는 새 ZIP이며 GitHub에 새 커밋하거나 기존 브랜치를 수정하지 않았습니다.
