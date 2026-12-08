"""
베이스라인 2개를 모델과 똑같은 방식으로 채점한다.

  ① 과거 부족 빈도 (주 베이스라인): 대여소별로 '그 전날까지' 부족했던 비율
     → "늘 비어 있는 대여소만 외우는" 수준의 성능. 모델은 이걸 이겨야 의미가 있다.
  ② 지난주 같은 요일: 7일 전 부족 여부(y_d7)를 그대로 점수로 사용

채점 순서 (모델과 같음):
  2024(검증)에서 F1이 가장 높은 임계값 선택 → 그 임계값 그대로 2025(평가) 채점

실행 (저장소 루트에서):  python -m src.baseline
결과: outputs/tables/results.csv 에 베이스라인 줄을 추가 (같은 이름 줄은 덮어씀)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.evaluate import evaluate, pick_threshold  # noqa: E402

VALID_START = "2024-01-01"            # 2023 학습 / 2024 검증 / 2025 평가
TEST_START = "2025-01-01"
RESULTS = ROOT / config.OUTPUTS / "tables" / "results.csv"


def past_rate(df):
    """대여소별로 오늘 정답은 빼고(shift(1)) 어제까지의 부족 비율을 누적 평균한다."""
    df = df.sort_values(["station_id", "date"])
    score = df.groupby("station_id")["y"].transform(lambda s: s.shift(1).expanding().mean())
    # 첫날처럼 과거가 없는 칸은 2023년(학습 기간) 전체 부족 비율로 채운다
    fill = df.loc[df["date"] < VALID_START, "y"].mean()
    return score.fillna(fill)


def run(df, score_col, name):
    """검증 기간에서 임계값을 고르고, 평가 기간을 그 임계값으로 채점한다."""
    d = df.assign(score=df[score_col])
    valid = d[(d["date"] >= VALID_START) & (d["date"] < TEST_START)]
    test = d[d["date"] >= TEST_START]
    t = pick_threshold(valid)
    row = evaluate(test, name, threshold=t)
    row["실험"] = "베이스라인"
    return row


def save(rows):
    """results.csv에 추가. 같은 '모델' 이름 줄이 있으면 새 결과로 바꾼다."""
    new = pd.DataFrame(rows)
    if RESULTS.exists():
        old = pd.read_csv(RESULTS, encoding="utf-8-sig")
        new = pd.concat([old[~old["모델"].isin(new["모델"])], new], ignore_index=True)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(RESULTS, index=False, encoding="utf-8-sig")


def main():
    df = pd.read_parquet(ROOT / config.PROCESSED / "final_table.parquet")
    df["date"] = df["date"].astype(str)

    df["score_past"] = past_rate(df)
    df["score_d7"] = df["y_d7"].fillna(0)

    rows = [run(df, "score_past", "B0 과거부족빈도"),
            run(df, "score_d7", "B1 지난주같은요일")]
    save(rows)

    cols = ["모델", "부족비율", "PR-AUC", "F1", "Recall", "Precision", "Top50_Recall", "Top50_Precision", "임계값"]
    print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))
    print(f"\n저장: {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
