"""모든 모델을 같은 기준으로 평가하는 함수."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_score, recall_score,
                             f1_score, confusion_matrix)


def topk_daily(df, k=50, date_col="date", y_col="y", s_col="score"):
    """날짜마다 점수 상위 k곳을 뽑아 Recall과 Precision을 구하고 평균 낸다.
    실제 부족이 0곳인 날은 Recall 계산에서 뺀다 (나눌 수가 없으니까)."""
    rec, prec = [], []
    for _, g in df.groupby(date_col):
        top = g.nlargest(k, s_col)
        hit = top[y_col].sum()
        prec.append(hit / len(top))
        if g[y_col].sum() > 0:
            rec.append(hit / g[y_col].sum())
    return np.mean(rec), np.mean(prec)


def evaluate(df, name, threshold=0.5, k=50,
             date_col="date", y_col="y", s_col="score"):
    """df: 평가 기간의 날짜, y_true(0/1), score(0~1). 지표 한 줄(dict)을 돌려준다."""
    y, s = df[y_col].values, df[s_col].values
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    top_r, top_p = topk_daily(df, k, date_col, y_col, s_col)
    return {
        "모델": name,
        "부족비율": y.mean(),                       # PR-AUC의 기준선
        "PR-AUC": average_precision_score(y, s),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "MacroF1": f1_score(y, pred, average="macro", zero_division=0),
        f"Top{k}_Recall": top_r,
        f"Top{k}_Precision": top_p,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "임계값": threshold,
    }


def pick_threshold(df_valid, y_col="y", s_col="score"):
    """검증 기간에서 F1이 가장 높은 임계값을 고른다. 평가(2025) 기간에는 쓰지 않는다."""
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.05, 0.96, 0.05):
        f = f1_score(df_valid[y_col], (df_valid[s_col] >= t).astype(int), zero_division=0)
        if f > best_f1:
            best_t, best_f1 = t, f
    return round(best_t, 2)