"""Load the real D LightGBM rebuild artifacts; score a held-out day, never train.
Input contract: GitHub research-web-integration @ 68efb652, src/rebuild_research.py.
No pickle loading. No replacement with the legacy seven-feature model.
"""
import argparse, hashlib, io, json, os, re, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
ROOT=Path(__file__).resolve().parent
FEATURES=['dow','month','is_weekend','is_holiday','docks','rent_d1','rent_d7','y_d7','stock17_d1','fcst_temp','fcst_rain','fcst_pop','retention','ret_x_pop','drop_x_pop']
SELECTED='D LightGBM'
FILES=['audit.json','validation_results.csv','results.csv','replay_day.csv','models/D_LightGBM.txt']

def read_bundle(path):
    """Accept a run directory or the original output ZIP, without extracting it."""
    if path.is_dir():
        roots=[p.parent for p in path.rglob('audit.json') if all((p.parent/f).is_file() for f in FILES)]
        if len(roots)!=1: raise ValueError(f'Need exactly one complete run directory; found {len(roots)}')
        return {f:(roots[0]/f).read_bytes() for f in FILES}
    with zipfile.ZipFile(path) as z:
        names=z.namelist(); roots=[]
        for n in names:
            if n.endswith('audit.json'):
                prefix=n[:-len('audit.json')]
                if all(prefix+f in names for f in FILES): roots.append(prefix)
        if len(roots)!=1: raise ValueError(f'Need exactly one complete run in ZIP; found {len(roots)}')
        if any(names.count(roots[0]+f)!=1 for f in FILES): raise ValueError('Duplicate ZIP entry')
        return {f:z.read(roots[0]+f) for f in FILES}

def weather_check(d, day, forecast):
    f=pd.read_csv(forecast,dtype={'date':str});f=f.loc[f.date.eq(day)].copy()
    if f.empty or f.duplicated(['nx','ny']).any(): raise ValueError('Forecast date or grid key invalid')
    issue=pd.Timestamp(day)-pd.Timedelta(days=1)+pd.Timedelta(hours=17)
    t=[f'temperature_{h:02d}' for h in range(7,11)];r=[f'precipitation_{h:02d}' for h in range(7,11)];p=[f'rain_probability_{h:02d}' for h in range(7,11)]
    f=f.loc[pd.to_datetime(f.forecast_issued_at,format='mixed',errors='raise').eq(issue)&f[t+r+p].notna().all(axis=1)].copy()
    f['fcst_temp']=f[t].mean(axis=1);f['fcst_rain']=f[r].sum(axis=1);f['fcst_pop']=f[p].max(axis=1)
    keys=['nx','ny'];cols=['fcst_temp','fcst_rain','fcst_pop']
    q=d.merge(f[keys+cols],on=keys,how='left',validate='many_to_one',suffixes=('','_source'))
    for c in cols:
        if not np.allclose(q[c],q[c+'_source'],rtol=0,atol=1e-8): raise ValueError(f'Forecast mismatch: {c}')
    return len(q)

def prepare(bundle, forecast, output):
    b=read_bundle(bundle);audit=json.loads(b['audit.json']);
    if audit.get('selected')!=SELECTED: raise ValueError('Expected independent rebuild selected D LightGBM; other run not accepted')
    v=pd.read_csv(io.BytesIO(b['validation_results.csv']));t=pd.read_csv(io.BytesIO(b['results.csv']))
    required=['모델','실험','PR-AUC','F1','임계값','Top50_Precision','Top50_Recall']
    for m in (v,t):
        if not set(required)<=set(m.columns) or m['모델'].duplicated().any(): raise ValueError('Invalid metrics schema or duplicate model')
        for c in required[2:]:
            if not m[c].between(0,1).all(): raise ValueError(f'Invalid metrics: {c}')
    if set(v['모델'])!=set(t['모델']):raise ValueError('Validation/test model set mismatch')
    vr=v.loc[v['모델'].eq(SELECTED)];tr=t.loc[t['모델'].eq(SELECTED)]
    if len(vr)!=1 or len(tr)!=1:raise ValueError('Missing D metrics')
    threshold=float(vr.iloc[0]['임계값'])
    if threshold!=float(tr.iloc[0]['임계값']):raise ValueError('Validation/test threshold mismatch')
    choice=v.loc[v['실험'].isin(['C','D'])].sort_values(['PR-AUC','F1','모델'],ascending=[False,False,True]).iloc[0]['모델']
    if choice!=SELECTED:raise ValueError('Audit-selected model differs from validation selection')
    d=pd.read_csv(io.BytesIO(b['replay_day.csv']),dtype={'station_id':str,'date':str})
    need=set(FEATURES+['date','station_id','station_name','gu','lat','lon','nx','ny','base_time','y'])
    if not need<=set(d.columns):raise ValueError(f'Missing columns: {sorted(need-set(d.columns))}')
    if d.empty or d.station_id.isna().any() or d.station_id.str.strip().eq('').any() or d.duplicated(['date','station_id']).any():raise ValueError('Missing/duplicate station key')
    if d.date.nunique()!=1:raise ValueError('One replay day required')
    day=d.date.iloc[0]
    if pd.Timestamp(day).strftime('%Y-%m-%d')!=day or not '2025-01-01'<=day<='2025-12-31':raise ValueError('Expected 2025 held-out date')
    x=d[FEATURES].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(x).all().all() or not d.base_time.eq(1700).all() or not d.y.isin([0,1]).all():raise ValueError('Invalid feature, label or issue time')
    date=pd.Timestamp(day)
    if not (x.dow.eq(date.dayofweek)&x.month.eq(date.month)&x.is_weekend.eq(int(date.dayofweek>=5))).all():raise ValueError('Calendar mismatch')
    if not (x.is_holiday.isin([0,1])&x.y_d7.isin([0,1])&x.docks.gt(0)&x.rent_d1.ge(0)&x.rent_d7.ge(0)&x.stock17_d1.ge(0)&x.fcst_pop.between(0,100)&x.fcst_rain.ge(0)&x.retention.ge(0)).all():raise ValueError('Feature range mismatch')
    if not (d.lat.between(37.3,37.8)&d.lon.between(126.6,127.3)).all():raise ValueError('Invalid station coordinates')
    p=x.fcst_pop/100
    if not (np.allclose(x.ret_x_pop,x.retention*p,atol=1e-9) and np.allclose(x.drop_x_pop,(1-x.retention)*p,atol=1e-9)):raise ValueError('Interaction mismatch')
    weather_rows=weather_check(d,day,forecast)
    model_text=b['models/D_LightGBM.txt'].decode('utf-8')
    settings=dict(re.findall(r'^\[([^:\n]+): (.*?)\]$',model_text,re.M))
    expected={'boosting':'gbdt','objective':'binary','num_iterations':'300','num_leaves':'31','is_unbalance':'1','seed':'42'}
    if any(settings.get(k)!=v for k,v in expected.items()) or not np.isclose(float(settings.get('learning_rate','nan')),.05):
        raise ValueError('Model training settings differ from GitHub train.py (including class imbalance handling)')
    model=lgb.Booster(model_str=model_text)
    if model.feature_name()!=FEATURES or model.dump_model().get('objective','').split()[0]!='binary':raise ValueError('Expected binary D model and exact feature order')
    score=model.predict(x,validate_features=True,num_threads=2);raw=model.predict(x,raw_score=True,num_threads=2);contrib=model.predict(x,pred_contrib=True,num_threads=2)
    if score.ndim!=1 or contrib.shape!=(len(x),len(FEATURES)+1) or not np.isfinite(contrib).all() or not np.isfinite(score).all() or not ((score>=0)&(score<=1)).all():raise ValueError('Invalid prediction/SHAP')
    if not np.allclose(contrib.sum(axis=1),raw,rtol=1e-8,atol=1e-8):raise ValueError('TreeSHAP additivity mismatch')
    d['score']=score;d['prediction']=(score>=threshold).astype(int);d['raw_score']=raw
    d['explanation']=[{'base':float(row[-1]),'features':dict(zip(FEATURES,map(float,row[:-1])))} for row in contrib]
    d=d.sort_values(['score','station_id'],ascending=[False,True]).reset_index(drop=True);d['rank']=np.arange(1,len(d)+1)
    top=d.head(50);cols=['station_id','station_name','gu','lat','lon','nx','ny','rank','score','prediction','raw_score','y','explanation']+FEATURES
    rec=lambda f:json.loads(f.to_json(orient='records',force_ascii=False,double_precision=15))
    payload={'mode':'replay','source':'독립 재학습 산출물 · 실제 D 모델로 재계산','date':day,'cutoff_kst':str(date-pd.Timedelta(hours=6)),'model':'D_LightGBM','threshold':threshold,'features':FEATURES,'scored_count':len(d),'top_count':len(top),'top_hits':int(top.y.sum()),'actual_positives':int(d.y.sum()),'weather_crosscheck':weather_rows,'metrics':rec(t),'validation_metrics':rec(v),'audit':audit,'model_settings':{k:settings[k] for k in [*expected,'learning_rate']},'artifact_sha256':{k:hashlib.sha256(z).hexdigest() for k,z in b.items()},'stations':rec(d[cols])}
    output.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=output.parent,suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as file:json.dump(payload,file,ensure_ascii=False,allow_nan=False)
        os.replace(tmp,output)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    print(f'{day}: D_LightGBM {len(d)} stations, top {len(top)} hits {int(top.y.sum())}; KMA and TreeSHAP checks passed')
    return payload

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True,help='ddareungi_retrained_models.zip or complete run folder');p.add_argument('--forecast',type=Path,default=ROOT/'inputs/forecast.csv');p.add_argument('--output',type=Path,default=ROOT/'ddareungi/research.json');a=p.parse_args();prepare(a.run,a.forecast,a.output)
if __name__=='__main__':main()
