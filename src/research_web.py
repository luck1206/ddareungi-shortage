"""Publish research predictions to the existing web app without altering its legacy model.
Run from repository root: python -m src.research_web --help
Only load trusted, team-produced joblib files. Data/artifacts remain outside Git.
"""
import argparse
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.train import EXPERIMENTS

ROOT = Path(__file__).resolve().parents[1]
LABEL = "shortage_transition_07_10"


def read_table(path):
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path, dtype={"station_id": str})
    else:
        raise ValueError(f"CSV/Parquet only: {path}")
    if "station_id" in df:
        df["station_id"] = df["station_id"].astype("string").str.strip()
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"], errors="raise").dt.strftime("%Y-%m-%d")
    return df


def unique(df, keys):
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate keys: {keys}")
    return df


def build_inputs(day, station_info, station_grid, forecast, lags, retention, holidays):
    """Assemble a day using research feature names; inputs must be as-of snapshots.
    forecast: original wide forecast.csv, including forecast_issued_at.
    lags and retention: date is the target day, computed using dates strictly before it.
    holidays: date, is_holiday (0/1), full calendar or holiday-only list.
    No unobserved values are filled with invented values.
    """
    day = pd.Timestamp(day).normalize()
    key = day.strftime("%Y-%m-%d")
    issue = day - pd.Timedelta(days=1) + pd.Timedelta(hours=17)
    grid = unique(station_grid[["station_id","nx","ny"]].copy(), ["station_id"])
    info = unique(station_info[["station_id","docks","lat","lon","gu"]].copy(), ["station_id"])
    f = unique(forecast.loc[forecast["date"] == key].copy(), ["nx","ny"])
    hours = ["07","08","09","10"]
    temp = [f"temperature_{h}" for h in hours]
    rain = [f"precipitation_{h}" for h in hours]
    pop = [f"rain_probability_{h}" for h in hours]
    if f.empty:
        raise ValueError("No KMA forecasts for target day")
    issued = pd.to_datetime(f["forecast_issued_at"], errors="raise")
    valid = issued.eq(issue) & f[temp+rain+pop].notna().all(axis=1)
    f = f.loc[valid].copy()
    if f.empty:
        raise ValueError("No complete forecast issued at D-1 17:00 KST")
    f[temp+rain+pop] = f[temp+rain+pop].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(f[temp+rain+pop].to_numpy()).all() or (f[temp+rain+pop] == -99).any().any():
        raise ValueError("Invalid forecast values")
    if (f[rain] < 0).any().any() or ((f[pop] < 0) | (f[pop] > 100)).any().any():
        raise ValueError("Invalid precipitation/POP")
    f["fcst_temp"] = f[temp].mean(axis=1)
    f["fcst_rain"] = f[rain].sum(axis=1)
    f["fcst_pop"] = f[pop].max(axis=1)
    f["base_time"] = 1700
    d = info.merge(grid, on="station_id", how="inner", validate="one_to_one")
    d = d.merge(f[["nx","ny","fcst_temp","fcst_rain","fcst_pop","base_time"]],
                on=["nx","ny"], how="left", validate="many_to_one")
    for t, cols in [(lags,["rent_d1","rent_d7","y_d7","stock17_d1"]),
                    (retention,["retention"])]:
        t = unique(t.loc[t["date"] == key, ["station_id"]+cols].copy(), ["station_id"])
        d = d.merge(t, on="station_id", how="left", validate="one_to_one")
    h = unique(holidays[["date","is_holiday"]].copy(), ["date"])
    if not h["is_holiday"].isin([0,1]).all():
        raise ValueError("Invalid holiday flag")
    d["date"] = key
    d["dow"], d["month"] = day.dayofweek, day.month
    d["is_weekend"] = int(day.dayofweek >= 5)
    d["is_holiday"] = int(h.loc[h["date"] == key,"is_holiday"].max()) if key in set(h["date"]) else 0
    d["ret_x_pop"] = d["retention"] * d["fcst_pop"] / 100
    d["drop_x_pop"] = (1-d["retention"]) * d["fcst_pop"] / 100
    return d


def score_day(df, saved, experiment, threshold, day):
    features = list(saved["features"])
    if features != EXPERIMENTS[experiment]:
        raise ValueError("Model feature names/order differ from GitHub train.py")
    model = saved["model"]
    if list(model.classes_) != [0,1]:
        raise ValueError("Expected binary class order [0,1]")
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    d = unique(df.loc[df["date"] == day].copy(), ["station_id","date"])
    if d.empty:
        raise ValueError("No rows for requested day")
    n = len(d)
    if not {"base_time","nx","ny"}.issubset(d):
        raise ValueError("Forecast provenance columns missing")
    x = d[features].apply(pd.to_numeric, errors="raise")
    # Conservative deployment policy: no silent substitutions for missing inputs.
    valid = np.isfinite(x.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    valid &= d["base_time"].eq(1700).fillna(False).to_numpy(dtype=bool)
    valid &= d[["nx","ny"]].notna().all(axis=1).to_numpy()
    valid &= x["fcst_pop"].between(0,100).fillna(False).to_numpy(dtype=bool)
    valid &= x["fcst_rain"].ge(0).fillna(False).to_numpy(dtype=bool)
    valid &= x["retention"].ge(0).fillna(False).to_numpy(dtype=bool)
    d = d.loc[valid].copy()
    if d.empty:
        raise ValueError("No complete eligible station rows; no predictions written")
    x = x.loc[valid]
    if experiment == "D":
        p = x["fcst_pop"]/100
        if not (np.allclose(x["ret_x_pop"],x["retention"]*p) and
                np.allclose(x["drop_x_pop"],(1-x["retention"])*p)):
            raise ValueError("Interaction features inconsistent")
    scores = model.predict_proba(x)[:,1]
    if not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any():
        raise ValueError("Invalid model scores")
    d["score"] = scores
    d["prediction"] = (scores >= threshold).astype(int)
    d = d.sort_values(["score","station_id"],ascending=[False,True]).reset_index(drop=True)
    d["rank"] = np.arange(1,len(d)+1)
    return d, n


def records(df):
    return json.loads(df.to_json(orient="records", force_ascii=False))


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd,tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(payload,f,ensure_ascii=False,allow_nan=False)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True)
    p.add_argument("--experiment",choices=["C","D"],required=True)
    p.add_argument("--algorithm",choices=["로지스틱","랜덤포레스트","LightGBM"],required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--web-root",type=Path,required=True,help="Extracted legacy app's ddareungi-final folder")
    p.add_argument("--mode",choices=["replay","snapshot"],default="replay")
    p.add_argument("--table",type=Path,help="Trusted final_table.parquet (historical replay only)")
    for name in ["station-info","station-grid","forecast","lags","retention","holidays"]:
        p.add_argument("--"+name,type=Path)
    p.add_argument("--asof",help="Snapshot provenance declaration, D-1 18:00 KST; required in snapshot mode")
    p.add_argument("--shap",action="store_true",help="Explain top 50, LightGBM only")
    a = p.parse_args()
    day = pd.Timestamp(a.date).strftime("%Y-%m-%d")
    cutoff = pd.Timestamp(day)-pd.Timedelta(days=1)+pd.Timedelta(hours=18)
    if a.mode=="replay":
        if not a.table or not "2025-01-01" <= day <= "2025-12-31":
            p.error("Replay requires --table and a 2025 held-out date")
        d = read_table(a.table)
    else:
        paths = [a.station_info,a.station_grid,a.forecast,a.lags,a.retention,a.holidays]
        if not all(paths) or not a.asof or pd.Timestamp(a.asof)!=cutoff:
            p.error("Snapshot requires six source tables and D-1 18:00 KST --asof")
        if pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)<cutoff:
            p.error("Prediction cutoff is in the future")
        d = build_inputs(day,*(read_table(x) for x in paths))
    metrics = pd.read_csv(a.results,encoding="utf-8-sig")
    match = metrics.loc[metrics["모델"]==f"{a.experiment} {a.algorithm}"]
    if len(match)!=1:
        raise ValueError("Exactly one matching model row required in results.csv")
    threshold = float(match.iloc[0]["임계값"])
    if a.model.name != f"{a.experiment}_{a.algorithm}.joblib":
        raise ValueError("Model filename does not match chosen experiment/algorithm")
    saved = joblib.load(a.model)  # trusted team files only
    scored,n = score_day(d,saved,a.experiment,threshold,day)
    cols = ["station_id","rank","score","prediction","retention","fcst_temp","fcst_rain","fcst_pop"]
    cols += [c for c in ["lat","lon","gu","docks","nx","ny","ret_x_pop","drop_x_pop"] if c in scored]
    if a.mode=="replay" and "y" in scored:
        cols.append("y")
    payload = {"mode":a.mode,"date":day,"cutoff_kst":str(cutoff),
        "label":LABEL,"model":a.model.name,"threshold":threshold,
        "features":saved["features"],"candidate_count":n,"scored_count":len(scored),
        "excluded_count":n-len(scored),"metrics_scope":"2025 test (team results.csv, not recomputed)",
        "metrics":records(metrics),"stations":records(scored[cols])}
    if a.shap:
        if a.algorithm!="LightGBM":
            p.error("--shap supports LightGBM only")
        import shap
        top = scored.head(50)
        sv = shap.TreeExplainer(saved["model"]).shap_values(top[saved["features"]])
        if isinstance(sv,list):
            sv = sv[1]
        if sv.ndim==3:
            sv = sv[:,:,1]
        if sv.shape!=(len(top),len(saved["features"])):
            raise ValueError("Unexpected SHAP shape")
        payload["shap"] = {str(sid):dict(zip(saved["features"],map(float,row)))
                           for sid,row in zip(top["station_id"],sv)}
    web = a.web_root / "ddareungi"
    if not (web/"index.html").is_file() or not (a.web_root/"ddareungi_server.py").is_file():
        raise ValueError("Extracted web app not found")
    atomic_json(web/"research.json",payload)
    shutil.copyfile(ROOT/"web_research"/"research.html",web/"research.html")
    print(f"Saved {len(scored)}/{n} eligible stations. Open http://localhost:3000/research.html")
    print("Snapshot provenance depends on trusted source tables; not a live API collector.")


if __name__=="__main__":
    main()
