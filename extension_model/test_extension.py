"""Run integration checks with actual historical replay and a synthetic future weather fixture ONLY.
No fixture saved as a real forecast. No live KMA API key needed for tests.
"""
from datetime import datetime
from pathlib import Path
import hashlib,tempfile,json
import numpy as np,pandas as pd
from predict_extension import *
from train_extension import freeze

def reject(fn):
 try:fn()
 except (ValueError,FileNotFoundError,AssertionError):return
 raise AssertionError('Expected rejection')

def main():
 r=replay('2025-12-31');assert r['scored_count']==2685 and r['actual_positives']==294 and r['top_hits']==22 and r['stats_asof']=='2024-12-31';assert all('y' in s for s in r['stations']);print('Actual 2025 E replay:',r['scored_count'],'stations;',r['top_hits'],'top50 true positives; SHAP additivity passed')
 # Replay forecast must match original actual issued forecasts for every station.
 w=forecast_rows(ROOT/'inputs/forecast.csv','2025-12-31');actual=pd.DataFrame(r['stations']);x=actual.merge(w,on=['nx','ny'],suffixes=('','_orig'),validate='many_to_one');assert len(x)==len(actual)
 for k in ['fcst_temp','fcst_rain','fcst_pop']:np.testing.assert_allclose(x[k],x[k+'_orig'],rtol=0,atol=1e-12)
 print('Actual E weather checked against original KMA CSV')
 # Date constraints / snapshot invariants.
 day='2026-12-13';now=datetime(2026,12,12,18,0,tzinfo=KST);s=get_stats(day);s2=get_stats('2026-12-20');assert len(s)==2763 and s.gu.nunique()==25 and s.equals(s2);assert s.stats_asof.eq('2025-12-31').all();m,th,a,*_=load_run();assert all(pd.Timestamp(p['asof'])<pd.Timestamp(p['period']+'-01' if len(p['period'])==7 else p['period']+'-01-01') for p in a['periods']);print('Fixed stats asof and same weekday/month lookup verified; 25 districts, 2763 stations')
 reject(lambda:score_next(day,now=datetime(2026,12,12,17,59,tzinfo=KST),allow_fetch=False));reject(lambda:score_next('2026-12-14',now=now,allow_fetch=False))
 # Private synthetic weather fixture tests inference path, never publish results as actual future predictions.
 g=s[['nx','ny']].drop_duplicates();g['date']=day;g['forecast_issued_at']=str(expected_issue(day));
 for col in WIDE:g[col]=10 if col.startswith('temperature') else 0 if col.startswith('precipitation') else 30
 with tempfile.TemporaryDirectory() as t:
  p=Path(t)/'fixture.csv';g.to_csv(p,index=False);q=score_next(day,now=now,path=p,allow_fetch=False);assert q['scored_count']==2763 and all('y' not in row for row in q['stations']);assert all(row['fcst_pop']==30 for row in q['stations']);print('SYNTHETIC-only future weather: 2763 predictions, 15 features, no actual label, SHAP additivity verified')
  g.loc[g.index[0],'forecast_issued_at']='2026-12-13 17:00';g.to_csv(p,index=False);reject(lambda:score_next(day,now=now,path=p,allow_fetch=False));g.loc[g.index[0],'forecast_issued_at']=str(expected_issue(day));g.loc[g.index[0],'temperature_07']=-99;g.to_csv(p,index=False);q=score_next(day,now=now,path=p,allow_fetch=False);assert q['excluded_count']>0 and q['scored_count']<2763
  print('Wrong issuance rejected, missing-grid stations excluded, before-cutoff/far-future rejected')
 # Directly test future changes cannot influence frozen stats; small controlled fixture.
 d=pd.date_range('2023-01-01','2023-03-01');ops=pd.DataFrame({'date':d,'station_id':1,'rent':np.arange(len(d))+1,'stock':5});y=pd.DataFrame({'date':d,'station_id':1,'y':np.arange(len(d))%2});rain=pd.DataFrame({'date':d,'rain':np.arange(len(d))%2});keys=pd.DataFrame({'station_id':[1],'month':[2],'dow':[1]});a1=freeze(keys,ops,y,rain,[], '2023-01-31');ops.loc[ops.date>'2023-01-31','rent']=999999;y.loc[y.date>'2023-01-31','y']=1;a2=freeze(keys,ops,y,rain,[],'2023-01-31');pd.testing.assert_frame_equal(a1,a2);print('Future operation/label perturbation does not affect frozen stats')
if __name__=='__main__':main()
