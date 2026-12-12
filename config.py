"""팀 공통 설정. 기간·기준값 같은 숫자는 여기에만 적고 다른 파일에서는 import해서 쓴다.
바꿀 때는 단톡방에 먼저 알린다."""

# 기간
DATA_START = "2022-12-01"   # 4주 평균 계산용으로 한 달 앞부터
START      = "2023-01-01"   # 분석 시작
END        = "2025-12-31"   # 분석 끝
TRAIN_END  = "2023-12-31"   # 2023 학습 / 2024 검증 / 2025 평가 (실제 분할은 src/baseline.py의 VALID_START, TEST_START)

# 시간
AM_HOURS    = [7, 8, 9]     # 출근 시간대 07~10시
CUTOFF_HOUR = 18            # 피처는 전날 18시까지의 정보만
FCST_ISSUE  = 17            # 전날 17시(KST) 발표 예보 사용 (= 08시 UTC)

# 타깃
SHORTAGE_MIN = 2            # 재고가 이 값 이하가 되면 부족(1). 정답은 07시 3대 이상 → 2대 이하
# 정답(y)으로 쓸 팀원 2 target 파일의 컬럼  ※ 팀 회의로 확정
#   "shortage_transition_07_10": 07시엔 3대 이상 있었는데 10시까지 2대 이하로 떨어짐 (기준2, 추천)
#   "shortage"                 : 07~10시 최소 재고 2대 이하 (기준1, 늘 비어 있는 대여소가 대부분)
TARGET_COL = "shortage_transition_07_10"

# 피처
ROLL_WEEKS = 4              # 지난 4주 같은 요일 평균
MIN_DAYS   = 2              # 평균에 쓸 날이 이보다 적으면 결측 처리  ※ 팀 회의로 확정
RAIN_MM    = 1.0            # 유지율: 07~10시 관측 강수 합이 이 값(mm) 이상이면 '비 온 날'
SHRINK_K   = 10             # 유지율: 비 온 날이 적은 대여소를 전체 평균 쪽으로 당기는 세기

# 기타
SEED = 42

# 경로
RAW       = "data/raw"
INTERIM   = "data/interim"
PROCESSED = "data/processed"
OUTPUTS   = "outputs"
