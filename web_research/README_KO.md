# 따릉이 연구 웹 — 실험 D 연동판

## 상태와 실행
이 번들은 팀원 1차 웹 ZIP(`ddareungi-final(2).zip`)의 스타일·서울 경계·지도/검색/후보선택 흐름을 사용해 수정한 **별도 사본**입니다. 기존 팀원 웹 전체는 `legacy/`에 보존되어 있고 GitHub는 수정하지 않았습니다. 기본 화면은 실험 D의 과거 평가 재현 전용입니다. 기존 별도 모델의 14일 예측과 퇴근/재고 회귀를 혼합하지 않습니다.

**현재 실제 D 모델과 재학습 산출물 ZIP이 제공되지 않았으므로 예측 데이터 `research.json`은 포함되지 않습니다.** 처음 `START_RESEARCH.bat`을 실행하면 지도 경계와 GitHub에 기록된 성능표, 데이터 준비 안내만 표시됩니다. 성능표는 문서 기록이지 이 번들의 신규 학습 결과가 아닙니다. 가짜 예측·가짜 SHAP은 제공하지 않습니다.

1. ZIP을 새 폴더에 압축 해제합니다.
2. 이전 대화에서 내려받은 `ddareungi_retrained_models.zip` (또는 실제 독립 재학습 결과 폴더)을 이 폴더에 둡니다. ZIP 내부에 아래 5개 파일이 함께 있어야 합니다.
3. `IMPORT_D_MODEL.bat`을 더블클릭합니다. 다른 이름의 ZIP은 BAT 위에 끌어놓을 수도 있습니다. Python 및 패키지 설치가 필요합니다. 성공하면 웹을 엽니다.
4. 이후에는 `START_RESEARCH.bat`으로 동일한 결과를 확인합니다.

```
audit.json
validation_results.csv
results.csv
replay_day.csv
models/D_LightGBM.txt
```

직접 실행(Windows PowerShell):

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_research.py --run "ddareungi_retrained_models.zip"
.\.venv\Scripts\python.exe serve_research.py
```

실제 모델은 LightGBM 텍스트 포맷을 직접 로드합니다. 모델/결과 파일은 신뢰할 수 있는 팀 산출물만 사용하십시오. 기존 연구 코드와 동일한 피처 15개 순서, 클래스, 검증/평가 임계값, D 후보 선정, 날짜, 상호작용, 실제 예보 원본의 집계, SHAP 합을 검사합니다. 예측은 `replay_day.csv`의 피처만 사용하며 y는 평가에만 사용합니다. 입력 파일이 잘못되면 저장 전에 중단합니다. `research.json`은 정상 생성된 경우에만 원자적으로 교체됩니다. 파일 SHA-256은 연결 기록이며 학습 진위 자체를 독립적으로 증명하지는 않습니다.

## GitHub 연구 코드 연결
기준 브랜치: https://github.com/luck1206/ddareungi-shortage/tree/research-web-integration (검토 SHA 68efb652a430d0c6a275026c99e25587794792d9).
- `fetch_forecast.py`, `make_forecast.py`, `make_station_grid.py`, `finalize_station_grid.py`, `forecast_team_check.py`: 기상 수집/격자/검증 연구 단계. 이 번들의 `inputs/forecast.csv`, `inputs/station_grid.csv`는 기존 팀원 파일의 사본입니다. 웹 추론 때 다시 수집하지 않습니다. 독립 재학습은 날짜별 스냅샷 격자를 사용하므로 고정 매핑을 강제하지 않습니다.
- `rebuild_research.py`: 재학습 및 A~D 비교, 유지율 계산, 공통 완전 입력 집단 구성. `train.py`의 EXPERIMENTS/make_models 및 `evaluate.py`의 평가 함수 사용.
- `export_rebuild_replay.py`: 원래 웹 JSON 내보내기. 이 번들은 해당 산출물 계약을 이용하는 `prepare_research.py`로 대체하여 전 대여소 TreeSHAP 및 원본 예보 대조를 추가했습니다. 기존 GitHub 코드는 변경하지 않습니다.
- `research_web.py`는 기존 팀 모델용 초기 어댑터입니다. 여기서는 독립 D 결과를 사용하므로 함께 실행할 필요가 없습니다.

## 배깅 실험 보완
문서에 기록된 독립 실행은 로지스틱 회귀 및 LightGBM의 A~D 8개 실험입니다. Random Forest는 기존 연구 코드에 구현되어 있지만 실제 재학습 결과가 미확보되어 있습니다. 아래 명령은 **연구 단계**에서만 실행합니다. 기존 결과 폴더를 덮어쓰지 마십시오. 동일 데이터/코호트/분할에서 모든 모델을 비교해야 하며, 새 결과를 이전 D 결과와 임의로 섞지 마십시오.

```powershell
# GitHub 연구 브랜치의 저장소 루트, 모든 원본 준비 후 실행
python -m src.rebuild_research --history input/history_features.csv --labels input/station_day_labels.parquet --forecast input/forecast.csv --grid input/station_grid.csv --holidays input/holidays_2022_2025.csv --observations input/asos --stations input/stations --v2zip input/seoul_bike_ml_v2_results.zip --output data/research_rebuild_all --algorithms LightGBM 로지스틱 랜덤포레스트
```
새 실행에서 선정 모델이 D LightGBM이 아니면 이 번들의 import는 중단됩니다. 팀과 선정 정책을 다시 확인하십시오. 실제 D 결과에서 전체 최고 AP는 B였으며, D는 유지율 포함 C/D 중 최고였습니다. 배깅과 성능 비교는 연구 단계에서, 웹은 D 모델 추론과 결과 설명에만 사용합니다.

## 검증 한계
- 발표 대상은 2025년 평가일 1일의 과거 재현. 2026년 실시간 서비스 아님.
- 실제 산출물이 없는 상태에서 UI 및 모의 입력·모델로 경로와 실패 처리를 테스트했습니다. 모의 모델/예측은 배포 파일에 포함하지 않았습니다. 실제 전체 학습·평가 결과는 재현하지 못했습니다.
- 과거 대여량 시간대 정의, 정보 공개시각, 기상청 공식 격자 번호 차이는 기존 검증 한계로 유지합니다. 완전 입력 사례만 사용한 편향 가능성도 있습니다. 위험 점수는 보정된 발생 확률이 아닙니다.
- 지도 경계는 기존 통계청 2018 자료. 기존의 외부 타일 의존성을 없애기 위해 기본 화면은 로컬 SVG 경계를 사용합니다.
- 실제 D 학습 모델과 결과 파일을 GitHub에 커밋하지 마십시오. 웹의 생성 research.json, 데이터, 가상환경도 팀 공유 정책에 따라 별도 전달하십시오.
