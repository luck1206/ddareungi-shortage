# 실험 E — 과거 고정 통계 기반 다음 날 부족 위험 예측

## 범위와 기존 연구 보존
이 디렉터리는 배포용 ddareungi_E_D_web_VSCode.zip에서 추출한 E 소스의 별도 사본이다. train_extension.py, predict_extension.py, test_extension.py는 배포 ZIP 원본과 byte-for-byte 동일하다. nextday.py는 그 ZIP의 공통 날짜/직렬화 함수만 옮긴 E 전용 호환 모듈이며 원래 D 웹 서버 모듈 전체가 아니다. 기존 D 및 A–D 소스, 모델, 결과는 수정하지 않는다. 웹 UI 자체는 배포 ZIP을 사용한다.

타깃: 07시대 최소 재고 >=3이고 08~10시대 중 최소 재고 <=2인 부족 전환. 전날 18시 기준 다음 날 예측. 전날 17시 기상청 격자 예보(07~10시)에서 평균 기온, 강수량 합, 최대 POP를 생성한다. 점수는 보정된 확률로 해석하지 않는다.

15개 피처: dow, month, is_weekend, is_holiday, docks, rent_weekday_mean, rent_month_weekday_mean, shortage_weekday_rate, stock17_weekday_mean, fcst_temp, fcst_rain, fcst_pop, retention, ret_x_pop, drop_x_pop.

## 고정 통계 및 누수 검사
- 2023년 1월은 준비 기간. 2~12월 학습의 각 월에는 이전 월 말까지 기록만 사용.
- 2024년 검증: 2023년 말까지 고정. 2025년 평가: 2024년 말까지 고정.
- 미래 추론: 2025-12-31까지 고정된 통계(실제 마지막 대여·재고 기록 2025-12-30), 2025-06 메타데이터. 2,763개 대여소, 25개 구, 232,092 월·요일별 행.
- 최소 2개 관측치가 부족한 경우 같은 대여소 전체 평균 등 과거 통계로만 대체. 유지율은 평일/공휴일 제외, 관측 강수 1mm 이상 기준 및 전체 유지율을 사용한 K=10 보정.
- 모델 입력과 날짜/격자/예보 발표시각 검증. 잘못된 발표시각 및 결측 격자를 처리하며 정상 예보 파일을 덮어쓰지 않는다.
- 고정 통계 이후의 대여·라벨 변경에 영향을 받지 않는 검사 포함. 자료의 실제 공개 시점과 거래 정의는 팀 기록 기반이므로 별도 확인 필요.

## 기록된 실제 연구 결과 (배포 ZIP 결과표)
학습 824,805행, 검증 867,311행, 평가 977,877행.

| E 모델 | 2024 검증 AP | 2025 평가 AP | 평가 F1 | 임계값 |
|---|---:|---:|---:|---:|
| 로지스틱 | 0.3415594437 | 0.3534744154 | 0.4060994484 | 0.60 |
| Random Forest | 0.3623582616 | 0.3672034318 | 0.4110592302 | 0.55 |
| LightGBM | 0.3648303776 | 0.3693523106 | 0.4110865816 | 0.65 |

LightGBM은 TreeSHAP을 위해 사전 지정했으며 검증 AP도 가장 높았다. 분류 임계값은 2024 F1 기준. D/E 모두 유효한 2025년 동일 709,766행에서 D AP 0.38816464496202785, E AP 0.39412373602482664; D F1 0.4227239339075125, E F1 0.4309317300075156. 동일행 Top50 precision D 0.43920227920227917, E 0.4562962962962963. E 전체 평가와 동일행 평가는 서로 다른 집단이다. 2025-12-31 E replay 2,685곳, 실제 양성 294곳, top50 적중 22곳. 2026년 이후 실제 성능은 미평가.

## 재현 방법
이 폴더에서 실행한다. Python 3.13.5, LightGBM 4.6.0, pandas 2.2.3 기록. 요구 라이브러리는 requirements.txt 참조.
1. python -m pip install -r requirements.txt
2. 기존 배포 ZIP에서 models/models/D_LightGBM.txt를 이 디렉터리 아래 동일 상대 경로에 복사한다. D 동일행 비교에 필요하다. 모델 파일과 대용량 원본 자료는 Git에 올리지 않는다.
3. 팀 공유 자료: history_features CSV, 팀원2 라벨 ZIP 내부 station_day_labels.parquet, forecast.csv, holidays_2022_2025.csv, 3개 ASOS 관측 XLS, 대여소 스냅샷 XLSX, seoul_bike_ml_v2_results.zip. 원시 데이터가 없으면 재학습할 수 없다.
4. 예시 (경로는 로컬 환경에 맞게 수정):
   python train_extension.py --history "C:/data/history_features.csv" --labels "C:/data/station_day_labels.parquet" --forecast "C:/data/forecast.csv" --holidays "C:/data/holidays_2022_2025.csv" --observations "C:/data/asos" --stations "C:/data/stations" --v2zip "C:/data/seoul_bike_ml_v2_results.zip" --output extension_run_new --algorithms LightGBM 로지스틱 랜덤포레스트
5. 기존 산출물 보존: 출력 폴더가 존재하면 중단. 검증된 산출물을 별도 보관 후 extension_run으로 연결. 재학습 없이 기존 배포 ZIP의 extension_run/ 폴더 전체와 inputs/forecast.csv를 복사해도 된다. audit.json에 기록된 산출물 해시를 확인한다.
6. python predict_extension.py --date 2025-12-31 --replay
7. python test_extension.py (원본 배포 산출물 및 forecast.csv 필요; 실제 2025 평가 및 가상 미래 예보 fixture 검사).
8. 미래 추론: .env.example을 .env로 복사해 KMA_API_KEY 설정. python predict_extension.py (서울 기준 전날 18시 이후 다음 날만). 인증키는 절대 Git에 커밋하지 않는다. 실제 인증 API 호출은 아직 미검증. 달력 범위 및 임시공휴일은 갱신 필요.

## 제한
2025-06 대여소 스냅샷과 2025년까지의 이력 기반이므로 현재 서울 모든 운영 대여소를 보장하지 않는다. 신설/폐쇄/운영 패턴 변화는 반영되지 않을 수 있다. 팀 자료의 공개일 및 원시 거래 집계 정의는 독립 검증하지 못했다. ASOS 강수 공란은 0으로 처리하는 팀 관행을 사용했다. 통계 기준일은 관측일 기준이며 원자료 실제 공개 지연 검증과 cutoff 경계(전날 18시) 검토가 별도로 필요하다. 원본 코드의 assert 검증이 비활성화되는 python -O로 실행하지 않는다. AI 활용 구현 및 테스트. 배포 ZIP의 원본 테스트 기록과 실제 미래 API 성공 여부는 구분한다.
