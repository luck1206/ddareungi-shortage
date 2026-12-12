# 이번 수정본 검사 기록

- 원본: 사용자 첨부 ddareungi-final(2).zip. 기존 파일은 legacy 아래에 보존. GitHub 파일 변경 없음.
- GitHub research-web-integration 브랜치 SHA 68efb652a430d0c6a275026c99e25587794792d9의 연구 피처/학습 설정/내보내기 계약과 비교.
- Python 문법 검사, Node JS 문법 검사: 통과.
- 실제 사용자 forecast.csv를 사용한 2025-12-31 기상예보 집계 검사 및 **테스트용 60개 가상 대여소와 테스트 모델**: 피처 구성, 모델 설정, 실제 LightGBM 추론, TreeSHAP 합계, 정렬 통과. 해당 테스트 모델과 결과는 배포하지 않음.
- 잘못된 상호작용 값 입력 시 중단 및 기존 결과 파일 보존: 통과.
- HTTP localhost Python 요청 200 확인. Chromium의 직접 localhost 접근은 실행환경 정책으로 차단. HTML/CSS/JS 및 JSON을 브라우저 DOM에 주입한 독립 테스트에서 미연결 상태 예측 차단, 지도 60개 핀, 상위 50 목록, 15개 SHAP, 검색, 후보 선택, 확대/초기화 및 CSV 다운로드 확인.
- 실제 독립 재학습 D 모델, 원본 학습 표, RF 평가 산출물 미확보. 이번 실제 전체 재학습 및 실제 D 결과 재현은 수행하지 못함. Windows BAT 더블클릭 미검증.
