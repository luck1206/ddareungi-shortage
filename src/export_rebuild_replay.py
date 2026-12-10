"""Export one held-out replay to an extracted copy of the original web app."""
import argparse, json, shutil
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from src.train import EXPERIMENTS

ROOT=Path(__file__).resolve().parents[1]

def export(run,web):
    audit=json.loads((run/'audit.json').read_text(encoding='utf-8'))
    exp,algo=audit['selected'].split(' ',1)
    if exp not in ('C','D'):raise ValueError('Retention candidate required')
    feats=EXPERIMENTS[exp]; name=f'{exp}_{algo}'
    d=pd.read_csv(run/'replay_day.csv',dtype={'station_id':str});d['date']=pd.to_datetime(d.date).dt.strftime('%Y-%m-%d')
    if d.date.nunique()!=1 or not d.date.str.startswith('2025-').all() or d.duplicated(['station_id','date']).any():raise ValueError('Invalid replay keys/date')
    if not np.isfinite(d[feats]).all().all() or not d.base_time.eq(1700).all():raise ValueError('Invalid inputs')
    results=pd.read_csv(run/'results.csv');validation=pd.read_csv(run/'validation_results.csv')
    row=results.loc[results['모델'].eq(audit['selected'])];vrow=validation.loc[validation['모델'].eq(audit['selected'])]
    if len(row)!=1 or len(vrow)!=1:raise ValueError('Missing metrics')
    threshold=float(row.iloc[0]['임계값'])
    if not 0<=threshold<=1 or threshold!=float(vrow.iloc[0]['임계값']):raise ValueError('Threshold mismatch')
    if algo=='LightGBM':
        model=lgb.Booster(model_file=str(run/'models'/f'{name}.txt'))
        if model.feature_name()!=feats:raise ValueError('Model feature mismatch')
        score=model.predict(d[feats],validate_features=True)
    else:
        saved=joblib.load(run/'models'/f'{name}.joblib')  # trusted local output only
        if saved['features']!=feats:raise ValueError('Model feature mismatch')
        score=saved['model'].predict_proba(d[feats])[:,1]
    if not np.isfinite(score).all() or ((score<0)|(score>1)).any():raise ValueError('Invalid scores')
    d['score']=score;d['prediction']=(score>=threshold).astype(int);d=d.sort_values(['score','station_id'],ascending=[False,True]);d['rank']=np.arange(1,len(d)+1)
    day=d.date.iloc[0];top=d.head(50);explanations={}
    if algo=='LightGBM':
        contrib=model.predict(top[feats],pred_contrib=True);raw=model.predict(top[feats],raw_score=True)
        if not np.allclose(contrib.sum(axis=1),raw,atol=1e-8):raise ValueError('SHAP additivity failed')
        explanations={sid:{'base':float(c[-1]),'features':dict(zip(feats,map(float,c[:-1])))} for sid,c in zip(top.station_id,contrib)}
    columns=['station_id','station_name','gu','lat','lon','nx','ny','docks','rank','score','prediction','retention','fcst_temp','fcst_rain','fcst_pop','y']
    def records(x):return json.loads(x.to_json(orient='records',force_ascii=False))
    payload={'mode':'replay','date':day,'cutoff_kst':str(pd.Timestamp(day)-pd.Timedelta(days=1)+pd.Timedelta(hours=18)),'model':name,'label':'shortage_transition_07_10','threshold':threshold,'features':feats,'scored_count':len(d),'top50_hits':int(top.y.sum()),'actual_positives':int(d.y.sum()),'metrics_scope':'2025 held-out, shared complete-case cohort','metrics':records(results),'validation_metrics':records(validation),'audit':audit,'stations':records(d[columns]),'shap':explanations}
    app=web/'ddareungi';index=app/'index.html'
    if not index.is_file() or not (web/'ddareungi_server.py').is_file():raise ValueError('Extract original web ZIP first')
    for path in [app/'research.html',app/'research.json',web/'serve_research.py',web/'START_RESEARCH.bat']:
        if path.exists():raise FileExistsError(path)
    (app/'research.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    shutil.copyfile(ROOT/'web_research'/'rebuild_replay.html',app/'research.html')
    shutil.copyfile(ROOT/'web_research'/'serve_research.py',web/'serve_research.py')
    shutil.copyfile(ROOT/'web_research'/'START_RESEARCH.bat',web/'START_RESEARCH.bat')
    html=index.read_text(encoding='utf-8');marker='<span class="demo">'
    if marker in html:html=html.replace(marker,'<a href="research.html" style="font-weight:700;color:#17665b">연구 모델 (2025 평가 재현)</a>'+marker,1)
    index.write_text(html,encoding='utf-8')
    print(f'{name}: {len(d)} eligible rows, top50 hits {int(top.y.sum())}; {day}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--web-root',type=Path,required=True);a=p.parse_args();export(a.run,a.web_root)
