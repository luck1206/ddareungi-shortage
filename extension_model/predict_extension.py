"""E inference: frozen 2025-12-31 stats + only target calendar and KMA forecast.
No latest rental/stock data, no target label at future inference. Keep D unchanged.
"""
from datetime import datetime,date,timedelta
from pathlib import Path
import hashlib,json,os,tempfile,re,threading
import numpy as np,pandas as pd,lightgbm as lgb
from nextday import KST,now_kst,tomorrow,cutoff,ROOT,WIDE,HOURS,records,expected_issue
E=['dow','month','is_weekend','is_holiday','docks','rent_weekday_mean','rent_month_weekday_mean','shortage_weekday_rate','stock17_weekday_mean','fcst_temp','fcst_rain','fcst_pop','retention','ret_x_pop','drop_x_pop']
META=['station_id','station_name','gu','lat','lon','nx','ny'];RUN=ROOT/'extension_run';WEATHER=ROOT/'extension_forecast';LOCK=threading.Lock()

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_run(run=RUN):
 run=Path(run);p=run/'audit.json'
 if not p.is_file():raise FileNotFoundError('E 학습 산출물 없음: train_extension.py 실행 후 연결해야 합니다.')
 a=json.loads(p.read_text(encoding='utf-8'));assert a['selected']=='E LightGBM' and a['features']==E and a['deploy_stats_asof']=='2025-12-31'
 for n,h in a['hashes'].items():
  if sha(run/n)!=h:raise ValueError('E 산출물 검증 실패: '+n)
 m=lgb.Booster(model_file=str(run/'E_LightGBM.txt'));assert m.feature_name()==E and m.num_trees()==300
 th=float(a['threshold']);v=pd.read_csv(run/'validation_results.csv');t=pd.read_csv(run/'results.csv');r=v[v['모델'].eq('E LightGBM')];assert len(r)==1 and np.isclose(float(r.iloc[0]['임계값']),th) and 0<=th<=1
 return m,th,a,records(v),records(t),records(pd.read_csv(run/'matched_results.csv'))

def holiday(day):
 h=json.loads((ROOT/'inputs/future_holidays.json').read_text(encoding='utf-8'));d=date.fromisoformat(day)
 if not date.fromisoformat(h['start'])<=d<=date.fromisoformat(h['end']):raise ValueError('공휴일 달력 범위 밖: inputs/future_holidays.json 공식 달력 갱신 필요')
 return int(day in h['dates'])

def forecast_rows(path,day):
 f=pd.read_csv(path,dtype={'date':str});f=f.loc[f.date.eq(day)].copy()
 if f.empty or f[['nx','ny']].isna().any().any() or f.duplicated(['nx','ny']).any():raise ValueError('E 예보 날짜/격자 오류')
 if not pd.to_datetime(f.forecast_issued_at,errors='coerce').eq(expected_issue(day)).all():raise ValueError('전날 17시 발표 예보만 허용')
 f[WIDE]=f[WIDE].apply(pd.to_numeric,errors='coerce');good=np.isfinite(f[WIDE]).all(axis=1)&f[WIDE].ne(-99).all(axis=1);tmp=[f'temperature_{h}' for h in HOURS];pcp=[f'precipitation_{h}' for h in HOURS];pop=[f'rain_probability_{h}' for h in HOURS];good &= f[pcp].ge(0).all(axis=1)&f[pop].ge(0).all(axis=1)&f[pop].le(100).all(axis=1);f=f.loc[good].copy();f['fcst_temp']=f[tmp].mean(axis=1);f['fcst_rain']=f[pcp].sum(axis=1);f['fcst_pop']=f[pop].max(axis=1);return f[['nx','ny','fcst_temp','fcst_rain','fcst_pop']]

def get_stats(day,run=RUN):
 t=pd.Timestamp(day);s=pd.read_csv(Path(run)/'fixed_stats.csv',dtype={'station_id':str,'stats_asof':str});s=s.loc[s.month.eq(t.month)&s.dow.eq(t.dayofweek)].copy();assert not s.empty and not s.station_id.duplicated().any() and s.stats_asof.eq('2025-12-31').all() and pd.to_datetime(s.stats_asof).lt(t).all();assert s.metadata_snapshot.eq('2025-06').all();return s

def fetch_weather(day,stats,path):
 """12 requests; no generated weather. Only commit fully validated coverage; existing files untouched."""
 import requests
 from dotenv import load_dotenv
 load_dotenv(ROOT/'.env');key=os.environ.get('KMA_API_KEY','').strip()
 if not key:raise ValueError('기상청 API 인증키 필요: .env에 KMA_API_KEY를 설정하세요. 기존 전날 17시 예보 CSV도 사용 가능.')
 grids=sorted(set(zip(stats.nx.astype(int),stats.ny.astype(int))));assert all(1<=x<=149 and 1<=y<=253 for x,y in grids)
 rows=[dict(date=day,nx=x,ny=y,forecast_issued_at=str(expected_issue(day))) for x,y in grids];issue=expected_issue(day).strftime('%Y%m%d%H');url='https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-dfs_shrt_grd'
 with requests.Session() as session:
  for h in HOURS:
   for var,name in [('TMP','temperature'),('PCP','precipitation'),('POP','rain_probability')]:
    try:
     r=session.get(url,params={'tmfc':issue,'tmef':day.replace('-','')+h,'vars':var,'authKey':key},timeout=(8,30));r.raise_for_status();vals=np.asarray([float(v) for v in re.split(r'[,\s]+',r.text.strip()) if v]);assert len(vals)==149*253 and np.isfinite(vals).all()
    except (requests.RequestException,ValueError,AssertionError) as e:raise ValueError(f'기상청 응답 오류 {var} {h}시 ({type(e).__name__}); 인증·권한·자료 제공 상태 확인') from None
    for row in rows:row[f'{name}_{h}']=float(vals[(row['ny']-1)*149+row['nx']-1])
 path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.csv');os.close(fd);tmp=Path(tmp)
 try:
  pd.DataFrame(rows).to_csv(tmp,index=False,encoding='utf-8-sig');valid=forecast_rows(tmp,day)
  if len(valid)!=len(grids):raise ValueError('기상청 응답에 결측·범위 오류 있음; 정상 예보 저장하지 않음')
  if os.name=='nt':os.rename(tmp,path)
  else:os.link(tmp,path)
 finally:tmp.unlink(missing_ok=True)

def score_frame(d,day,model,th,a,mode,run=RUN,matched=None):
 n=len(d);d=d.loc[np.isfinite(d[E]).all(axis=1)].copy();assert not d.empty and not d.station_id.duplicated().any();assert d.fcst_pop.between(0,100).all() and d.fcst_rain.ge(0).all() and d.shortage_weekday_rate.between(0,1).all();p=d.fcst_pop/100;assert np.allclose(d.ret_x_pop,d.retention*p) and np.allclose(d.drop_x_pop,(1-d.retention)*p)
 x=d[E];score=model.predict(x,validate_features=True,num_threads=2);assert np.isfinite(score).all() and ((0<=score)&(score<=1)).all();sh=model.predict(x,pred_contrib=True,validate_features=True,num_threads=2);raw=model.predict(x,raw_score=True,validate_features=True,num_threads=2);assert sh.shape==(len(d),16) and np.allclose(sh.sum(axis=1),raw,rtol=0,atol=1e-8)
 d['score']=score;d['prediction']=(score>=th).astype(int);d['explanation']=[{'base_value':float(row[-1]),'features':{k:float(v) for k,v in zip(E,row[:-1])}} for row in sh];d=d.sort_values(['score','station_id'],ascending=[False,True]);d['rank']=np.arange(1,len(d)+1);cols=list(dict.fromkeys(META+['rank','score','prediction','explanation']+E+(['y'] if mode=='replay' else [])));r={'mode':mode,'date':day,'cutoff_kst':cutoff(day).isoformat(),'model':'E_LightGBM','threshold':th,'features':E,'scored_count':len(d),'candidate_count':n,'excluded_count':n-len(d),'stats_asof':str(d.stats_asof.iloc[0]),'metadata_snapshot':a['deploy_metadata_snapshot'] if mode!='replay' else '당시 공개된 스냅샷','source':'과거 고정 통계 및 기상청 전날 17시 예보','stations':records(d[cols])}
 if mode=='replay':r.update(actual_positives=int(d.y.sum()),top_hits=int(d.head(50).y.sum()))
 return r

def score_next(day,run=RUN,now=None,path=None,allow_fetch=True):
 now=now or now_kst()
 if day!=tomorrow(now) or now<cutoff(day):raise ValueError('서울 기준 다음 날 예측은 전날 18시 이후 가능합니다.')
 if day<='2025-12-31':raise ValueError('고정 통계 기준일 이후 날짜만 예측 가능')
 m,th,a,*_=load_run(run);s=get_stats(day,run);s['is_weekend']=int(pd.Timestamp(day).dayofweek>=5);s['is_holiday']=holiday(day);path=Path(path or WEATHER/day/'forecast.csv')
 with LOCK:
  if not path.is_file():
   if not allow_fetch:raise FileNotFoundError('실제 예보 CSV 필요')
   fetch_weather(day,s,path)
  f=forecast_rows(path,day)
 d=s.merge(f,on=['nx','ny'],how='left',validate='many_to_one');p=d.fcst_pop/100;d['ret_x_pop']=d.retention*p;d['drop_x_pop']=(1-d.retention)*p;return score_frame(d,day,m,th,a,'extension',run)

def replay(day,run=RUN):
 m,th,a,*_=load_run(run);d=pd.read_csv(Path(run)/'replay_day.csv',dtype={'station_id':str,'date':str,'stats_asof':str});d=d.loc[d.date.eq(day)].copy()
 if d.empty:raise FileNotFoundError('확보된 E 평가일이 아닙니다.')
 assert pd.to_datetime(d.stats_asof).lt(pd.Timestamp(day)).all();return score_frame(d,day,m,th,a,'replay',run)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--date',default=tomorrow());p.add_argument('--replay',action='store_true');args=p.parse_args();d=replay(args.date) if args.replay else score_next(args.date);print(d['model'],d['date'],d['scored_count'],'stations, stats asof',d['stats_asof'])
