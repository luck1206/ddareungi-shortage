F LightGBM v4 — 기존 v3에서 정상 실행된 가상환경과 공식 파일 유지

[작은 패치 적용]
1. VS Code에서 실행 중인 v3 서버 Ctrl+C로 종료.
2. 기존 프로그램 폴더( RUN_F_REPLAY.py, f_replay.py, inputs, ddareungi가 함께 보이는 폴더)를 백업.
3. v4 패치 ZIP 안의 파일/폴더를 그 폴더에 복사, 같은 이름은 덮어쓰기.
   inputs/station_names.csv만 추가되며, 기존 공식 joblib/parquet 세 파일은 덮어쓰거나 삭제하지 않음.
4. 기존에 성공한 가상환경의 Python으로 실행:
   .\.venv\Scripts\python.exe RUN_F_REPLAY.py
   (이미 환경을 활성화했다면 python RUN_F_REPLAY.py)
5. 터미널에 표시되는 실제 접속 주소를 이용. 기본 http://127.0.0.1:8878/f-replay/
   포트가 사용 중이면 다른 포트가 자동 배정됨. 헤더 v4 확인.

[전체 ZIP으로 새로 시작하는 경우]
압축을 풀고 ddareungi_F_web_v4 폴더에서 기존에 성공한 가상환경의 Python 실행 경로를 사용하거나,
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe RUN_F_REPLAY.py
requirements.txt는 사용자 PC에서 성공한 환경에 맞춰 고정. 기존 환경이 정상이라면 재설치 불필요.

[확인]
2025-12-08 선택, F 모델 예측 실행, 100곳 선택, 실제 결과 확인.
공식 Top50 = 42/50, 사용자 Top100 = 76/100, B0 Top100 = 63/100.
K 변경은 위험 점수/임계값 0.65/공식 Top50/혼동행렬에 영향을 주지 않음.
추천 목록은 서울 전체 위험 순위. 자치구/검색은 화면 필터이며 평가 범위를 바꾸지 않음.
수동 재배치 후보는 추천 수와 독립적으로 유지. 기존 후보 CSV 기능 유지.
K가 당일 평가 대여소 수를 넘으면 평가 가능한 수만 추천.
B0: 공식 src/baseline.py의 shift(1).expanding().mean(), 과거 없으면 2023 부족률, 임계값 0.20.
명칭: 기존 팀 D/E ZIP의 2025-06 스냅샷 2763개; 대여소 번호와 구, 위치 약 50m 이내 일치 시 표시.
공식 원본 엑셀 직접 대조는 미실시. 스냅샷 표시용 정보이고 당시 명칭을 보장하지 않음. 미확인 번호 유지.
2025년 결과 공개 전에는 B0 비교와 당일 실제 정답을 응답에서 제외.

[검증 범위]
B0 994511행 전수 평가: 공식 6개 성능 지표 일치.
F 12/8, 12/10, 7/16 실제 재추론 공식 점수 일치. 기존 F 전수 검증 기록 보존.
Python 단위 테스트 9개 통과. 실제 재추론 결과를 주입한 Chromium 화면 기능 테스트 통과.
Windows의 pyarrow 정규 로더/외부 지도 타일은 이번에 직접 재시험하지 않음.
상세 v4_verification.json. 공식 모델 및 데이터 수정/재학습 없음.
