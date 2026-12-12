"""E: frozen historical statistics. Separate from D; no current operating data at inference.
Original research branch source: src/rebuild_research.py, train.py, evaluate.py (68efb65).
"""
import argparse, io, json, zipfile, re, hashlib, platform
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb,joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support,confusion_matrix,f1_score
from pyproj import Proj
KEY=['station_id','date']; META=['station_id','station_name','gu','lat','lon','docks','nx','ny']; STAT=['rent_weekday_mean','rent_month_weekday_mean','shortage_weekday_rate','stock17_weekday_mean','retention']; E=['dow','month','is_weekend','is_holiday','docks',*STAT[:4],'fcst_temp','fcst_rain','fcst_pop','retention','ret_x_pop','drop_x_pop'];D=['dow','month','is_weekend','is_holiday','docks','rent_d1','rent_d7','y_d7','stock17_d1','fcst_temp','fcst_rain','fcst_pop','retention','ret_x_pop','drop_x_pop']
PUB={'2022-06':'2022-07-11','2022-12':'2023-01-28','2023-06':'2023-07-28','2023-12':'2024-02-13','2024-06':'2024-07-12','2024-12':'2025-01-16','2025-06':'2025-07-28'}
P=Proj(proj='lcc',lat_1=30,lat_2=60,lat_0=38,lon_0=126,R=6371008.77,units='m')
ROOT=Path(__file__).resolve().parent

def unique(x,k=KEY):
 if x[k].isna().any().any() or x.duplicated(k).any():raise ValueError('bad keys '+str(k))
 return x

def dated(d):
 d['date']=pd.to_datetime(d.date,format='%Y-%m-%d',errors='raise');return d

def station_frame(raw,snap):
 ids=pd.to_numeric(raw.iloc[:,0],errors='coerce');raw=raw.loc[ids.notna()].copy();ids=ids.loc[raw.index];assert (ids%1==0).all()
 xy=raw.iloc[:,[4,5]].apply(pd.to_numeric,errors='coerce');caps=raw.iloc[:,[7,8]].apply(pd.to_numeric,errors='coerce').sum(axis=1,min_count=1)
 d=unique(pd.DataFrame({'station_id':ids.astype('int64'),'docks':caps,'lat':xy.iloc[:,0],'lon':xy.iloc[:,1],'gu':raw.iloc[:,2],'station_name':raw.iloc[:,1]}),['station_id']);d=d.loc[d.lat.between(37.3,37.8)&d.lon.between(126.6,127.3)&d.docks.gt(0)].copy();x,y=P(d.lon.to_numpy(),d.lat.to_numpy());d['nx']=np.floor(x/5000+43+.5).astype('int64');d['ny']=np.floor(y/5000+136+.5).astype('int64');d['snapshot']=snap;return d

def metadata(folder,v2zip):
 with zipfile.ZipFile(v2zip) as z:
  frames=[station_frame(pd.read_csv(io.BytesIO(z.read('ml_pipeline_v2/source_metadata/stations_2022_06.csv')),encoding='cp949',header=None),'2022-06'),station_frame(pd.read_excel(io.BytesIO(z.read('ml_pipeline_v2/source_metadata/stations_2022_12.xlsx')),header=None),'2022-12')]
 for p in sorted(folder.glob('*.xlsx')):
  m=re.search(r'(?:20)?(23|24|25)\s*\.\s*(0?6|12)\s*월',p.name)
  if m:
   s=f'20{m.group(1)}-{int(m.group(2)):02d}'
   if s in PUB:frames.append(station_frame(pd.read_excel(p,header=None),s))
 d=unique(pd.concat(frames,ignore_index=True),['snapshot','station_id']);assert set(d.snapshot)==set(PUB);return d

def labels(path):
 cols=KEY+[f'stock_min_{h}' for h in range(7,11)]+['new_10','old_10'];x=unique(dated(pd.read_parquet(path,columns=cols) if path.suffix=='.parquet' else pd.read_csv(path,usecols=cols)));s=x[cols[2:6]];ok=s.notna().all(axis=1);assert x.new_10.notna().equals(ok) and x.old_10.notna().equals(ok);x=x.loc[ok].copy();s=s.loc[ok];assert x.new_10.eq((s.iloc[:,0]>=3)&(s.iloc[:,1:].min(axis=1)<=2)).all() and x.old_10.eq(s.min(axis=1)<=2).all();x['y']=x.new_10.astype('int8');return x[KEY+['y']].copy()

def weather(path):
 f=unique(dated(pd.read_csv(path)),['date','nx','ny']);cols=[[f'{v}_{h:02d}' for h in range(7,11)] for v in ['temperature','precipitation','rain_probability']];flat=sum(cols,[]);ok=pd.to_datetime(f.forecast_issued_at,errors='raise').eq(f.date-pd.Timedelta(hours=7));ok &= np.isfinite(f[flat]).all(axis=1)&f[flat].ne(-99).all(axis=1)&f[cols[1]].ge(0).all(axis=1)&f[cols[2]].ge(0).all(axis=1)&f[cols[2]].le(100).all(axis=1);f=f.loc[ok].copy();f['fcst_temp']=f[cols[0]].mean(axis=1);f['fcst_rain']=f[cols[1]].sum(axis=1);f['fcst_pop']=f[cols[2]].max(axis=1);return f[['date','nx','ny','fcst_temp','fcst_rain','fcst_pop']]

def rain_days(folder):
 files=sorted(folder.glob('*실제 관측*.xls'));assert len(files)==3
 a=pd.concat([pd.read_csv(f,sep=None,engine='python',encoding='cp949') for f in files],ignore_index=True);a['t']=pd.to_datetime(a['일시'],format='mixed',errors='raise');assert a['지점'].eq(108).all() and not a.t.duplicated().any();a=a.loc[a.t.dt.hour.isin([8,9,10])].copy();a['date']=a.t.dt.normalize();a['mm']=pd.to_numeric(a['강수량(mm)'],errors='raise').fillna(0);assert not a.mm.lt(0).any();q=a.groupby('date').mm.agg(['size','sum']);return q.loc[q['size']==3,'sum'].ge(1).astype('int8').rename('rain').reset_index()

def calendar(d,hol):
 d['dow']=d.date.dt.dayofweek;d['month']=d.date.dt.month;d['is_weekend']=d.dow.ge(5).astype('int8');d['is_holiday']=d.date.isin(hol).astype('int8');return d

def interactions(d):
 p=d.fcst_pop/100;d['ret_x_pop']=d.retention*p;d['drop_x_pop']=(1-d.retention)*p;return d

def freeze(keys,ops,y,rain,hol,asof):
 """Only source dates <= asof. No target labels or future ops. Same-target weekday for all weekday stats."""
 asof=pd.Timestamp(asof);k=unique(keys[['station_id','month','dow']].copy(),['station_id','month','dow']);r=ops.loc[ops.date.le(asof)].copy();q=y.loc[y.date.le(asof)].copy();assert r.date.max()<=asof and q.date.max()<=asof
 for d in (r,q):d['dow']=d.date.dt.dayofweek;d['month']=d.date.dt.month
 def agg(d,col,group,name,min_n=2):
  a=d.groupby(group,observed=True)[col].agg(['mean','count']).reset_index();a[name]=a['mean'].where(a['count']>=min_n);return a[group+[name]]
 for col,name,d in [('rent','rent_weekday_mean',r),('stock','stock17_weekday_mean',r),('y','shortage_weekday_rate',q)]:
  k=k.merge(agg(d,col,['station_id','dow'],name),on=['station_id','dow'],how='left',validate='many_to_one');a=agg(d,col,['station_id'],name+'_fallback');k=k.merge(a,on='station_id',how='left',validate='many_to_one');k[name]=k[name].fillna(k.pop(name+'_fallback'))
 k=k.merge(agg(r,'rent',['station_id','month','dow'],'rent_month_weekday_mean'),on=['station_id','month','dow'],how='left',validate='many_to_one');k['rent_month_weekday_mean']=k.rent_month_weekday_mean.fillna(k.rent_weekday_mean)
 a=r[['station_id','date','rent']].dropna().merge(rain,on='date',validate='many_to_one');a=a.loc[(a.date.dt.dayofweek<5)&~a.date.isin(hol)].copy();g=a.groupby('rain').rent.agg(['sum','count']);global_ratio=(g.loc[1,'sum']/g.loc[1,'count'])/(g.loc[0,'sum']/g.loc[0,'count']) if set(g.index)=={0,1} and g.loc[0,'sum']>0 else np.nan
 a['rn']=a.rain;a['dn']=1-a.rain;a['rs']=a.rent*a.rain;a['ds']=a.rent*(1-a.rain);b=a.groupby('station_id')[['rn','dn','rs','ds']].sum();raw=((b.rs/b.rn)/(b.ds/b.dn)).where((b.rn>=1)&(b.dn>=2)&(b.ds>0));b['retention']=((b.rn*raw+10*global_ratio)/(b.rn+10)).where(raw.notna(),global_ratio);k=k.merge(b[['retention']].reset_index(),on='station_id',how='left',validate='many_to_one');k['retention']=k.retention.fillna(global_ratio);k['stats_asof']=asof.strftime('%Y-%m-%d');return k

def rolling_retention(ops,rain,hol,y):
 r=ops[['station_id','date','rent']].dropna().merge(rain,on='date',validate='many_to_one');r=r.loc[(r.date.dt.dayofweek<5)&~r.date.isin(hol)].sort_values(KEY).copy();r['rn']=r.groupby('station_id').rain.cumsum();r['dn']=(1-r.rain).groupby(r.station_id).cumsum();r['rs']=(r.rent*r.rain).groupby(r.station_id).cumsum();r['ds']=(r.rent*(1-r.rain)).groupby(r.station_id).cumsum();raw=((r.rs/r.rn)/(r.ds/r.dn)).where((r.rn>=1)&(r.dn>=2)).replace([np.inf,-np.inf],np.nan);day=r.groupby('date').agg(rain=('rain','first'),s=('rent','sum'),n=('rent','size'));g=((day.s*day.rain).cumsum()/(day.n*day.rain).cumsum())/((day.s*(1-day.rain)).cumsum()/(day.n*(1-day.rain)).cumsum());g=r.date.map(g.replace([np.inf,-np.inf],np.nan));r['retention']=((r.rn*raw+10*g)/(r.rn+10)).where(raw.notna(),g);r=r[KEY+['retention']].rename(columns={'date':'retention_asof'});return pd.merge_asof(y[KEY].sort_values('date'),r.sort_values('retention_asof'),left_on='date',right_on='retention_asof',by='station_id',direction='backward',allow_exact_matches=False)

def build(a):
 h=unique(dated(pd.read_csv(a.history,dtype={'station_id':'int64'}).rename(columns={'morning_rentals_d1':'rent_d1','morning_rentals_d7':'rent_d7','stock_17_d1':'stock17_d1'})))[KEY+['rent_d1','rent_d7','stock17_d1']];prev=h[KEY+['rent_d1']].dropna().copy();prev.date+=pd.Timedelta(days=6);cross=h[KEY+['rent_d7']].dropna().merge(prev,on=KEY,validate='one_to_one');assert cross.rent_d1.eq(cross.rent_d7).all();assert (h[['rent_d1','rent_d7','stock17_d1']].fillna(0)>=0).all().all();ops=h[KEY+['rent_d1','stock17_d1']].rename(columns={'rent_d1':'rent','stock17_d1':'stock'}).copy();ops.date-=pd.Timedelta(days=1)
 y=labels(a.labels);rain=rain_days(a.observations);hol=pd.to_datetime(pd.read_csv(a.holidays).query("isHoliday == 'Y'").date).unique();m=metadata(a.stations,a.v2zip);avail=sorted((pd.Timestamp(d)+pd.Timedelta(days=1),s) for s,d in PUB.items());snap={d:max(v for v in avail if v[0]<=d-pd.Timedelta(days=1))[1] for d in pd.date_range('2023-01-01','2025-12-31')};d=y.copy();d['snapshot']=d.date.map(snap);d=d.merge(m,on=['station_id','snapshot'],how='left',validate='many_to_one');f=weather(a.forecast);d=d.merge(f,on=['date','nx','ny'],how='left',validate='many_to_one');d=calendar(d,hol);d['period']=np.where(d.date.dt.year==2023,d.date.dt.strftime('%Y-%m'),d.date.dt.strftime('%Y'));parts=[];periods=[]
 for period,g in d.groupby('period',sort=True):
  start=pd.Timestamp(period+'-01' if len(period)==7 else period+'-01-01');asof=start-pd.Timedelta(days=1)
  if asof<pd.Timestamp('2023-01-01'):continue
  k=g[['station_id','month','dow']].drop_duplicates();s=freeze(k,ops,y,rain,hol,asof);q=g.merge(s,on=['station_id','month','dow'],validate='many_to_one',how='left');assert pd.to_datetime(q.stats_asof).lt(q.date).all();q=interactions(q);ok=np.isfinite(q[E]).all(axis=1);periods.append({'period':period,'asof':str(asof.date()),'candidates':len(q),'valid':int(ok.sum())});parts.append(q.loc[ok,list(dict.fromkeys(KEY+META[1:]+['y','stats_asof']+E))].loc[:,lambda x:~x.columns.duplicated()].copy());print('FREEZE',period,int(ok.sum()),flush=True)
 e=pd.concat(parts,ignore_index=True);del d,parts
 # Deploy with final year-end frozen statistics and the latest snapshot published by that cutoff.
 last=m.loc[m.snapshot.eq('2025-06'),META].copy();k=last[['station_id']].merge(pd.DataFrame({'month':range(1,13)}),how='cross').merge(pd.DataFrame({'dow':range(7)}),how='cross');deploy=freeze(k,ops,y,rain,hol,'2025-12-31').merge(last,on='station_id',validate='many_to_one');deploy=deploy.loc[np.isfinite(deploy[STAT]).all(axis=1)].copy();deploy['metadata_snapshot']='2025-06';
 # Reconstruct D features only on the E 2025 rows, using original rolling retention; compare matched rows.
 test=e.loc[e.date.dt.year.eq(2025),KEY+['y','dow','month','is_weekend','is_holiday','docks','fcst_temp','fcst_rain','fcst_pop']].copy();y7=y.rename(columns={'y':'y_d7'}).copy();y7.date+=pd.Timedelta(days=7);test=test.merge(h,on=KEY,how='left',validate='one_to_one').merge(y7,on=KEY,how='left',validate='one_to_one');rr=rolling_retention(ops,rain,hol,test);test=test.merge(rr[KEY+['retention']],on=KEY,validate='one_to_one');test=interactions(test);test=test.loc[np.isfinite(test[D]).all(axis=1)].copy()
 audit={'source_history_rows':len(h),'valid_label_rows':len(y),'label_positives':int(y.y.sum()),'lag_crosscheck':len(cross),'valid_forecast_rows':len(f),'complete_asos_days':len(rain),'periods':periods,'deploy_stats_asof':'2025-12-31','deploy_metadata_snapshot':'2025-06','deploy_stations':int(deploy.station_id.nunique()),'deploy_stats_rows':len(deploy),'latest_rent_stock_date':str(ops.loc[ops[['rent','stock']].notna().any(axis=1),'date'].max().date()),'latest_label_date':str(y.date.max().date()),'comparison_rows':len(test),'source_caveats':'Team morning rental/stock definition and metadata publication dates not independently verified; ASOS blanks=0 convention; no newer stations; station mean fallback only, pooled retention fallback; 2023 Jan warmup excluded.'};return e,deploy,test,audit

def metrics(d,score,threshold,name):
 y=d.y.to_numpy();p=score>=threshold;pr,re,f,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0);tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel();r=d[KEY+['y']].assign(score=score).sort_values(['date','score','station_id'],ascending=[True,False,True]);top=r.groupby('date',sort=False).head(50);hits=top.groupby('date').y.sum();pos=r.groupby('date').y.sum();return {'모델':name,'실험':'E' if name.startswith('E ') else 'D','PR-AUC':float(average_precision_score(y,score)),'Precision':float(pr),'Recall':float(re),'F1':float(f),'MacroF1':float(f1_score(y,p,average='macro',zero_division=0)),'Top50_Precision':float((hits/top.groupby('date').size()).mean()),'Top50_Recall':float((hits/pos.replace(0,np.nan)).mean()),'임계값':float(threshold),'TP':int(tp),'FP':int(fp),'FN':int(fn),'TN':int(tn),'rows':len(y),'부족비율':float(y.mean())}

def train(e,deploy,matched,a,audit):
 out=a.output;out.mkdir(parents=True,exist_ok=False);deploy.to_csv(out/'fixed_stats.csv',index=False,encoding='utf-8-sig');audit['year_counts']={str(k):{'rows':len(g),'positive':int(g.y.sum())} for k,g in e.groupby(e.date.dt.year)};tr,va,te=[e.loc[e.date.dt.year.eq(year)].copy() for year in (2023,2024,2025)];assert all(x.y.nunique()==2 for x in (tr,va,te));valid=[];test=[];common=[];models={'로지스틱':make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42)),'LightGBM':lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,is_unbalance=True,random_state=42,verbosity=-1,n_jobs=a.threads),'랜덤포레스트':RandomForestClassifier(n_estimators=200,min_samples_leaf=20,class_weight='balanced',n_jobs=a.threads,random_state=42)};match=matched[KEY+['y']].merge(te[KEY+E],on=KEY,validate='one_to_one');dm=lgb.Booster(model_file=str(ROOT/'models/models/D_LightGBM.txt'));assert dm.feature_name()==D;common.append(metrics(matched,dm.predict(matched[D],num_threads=a.threads),.55,'D LightGBM'));print('D MATCHED',common[0],flush=True)
 for name in a.algorithms:
  model=models[name];print('TRAIN',name,len(tr),flush=True);model.fit(tr[E],tr.y);v=model.predict_proba(va[E])[:,1];t=model.predict_proba(te[E])[:,1];th=max(np.arange(.05,1,.05),key=lambda p:f1_score(va.y,v>=p,zero_division=0));valid.append(metrics(va,v,th,'E '+name));test.append(metrics(te,t,th,'E '+name));common.append(metrics(match,model.predict_proba(match[E])[:,1],th,'E '+name));joblib.dump({'model':model,'features':E,'threshold':float(th)},out/f'E_{name}.joblib');
  if name=='LightGBM':model.booster_.save_model(str(out/'E_LightGBM.txt'))
  print('RESULT',test[-1],flush=True);pd.DataFrame(valid).to_csv(out/'validation_results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(test).to_csv(out/'results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(common).to_csv(out/'matched_results.csv',index=False,encoding='utf-8-sig')
 audit['selected']='E LightGBM';audit['selection']='LightGBM fixed in advance for TreeSHAP; threshold selected by 2024 F1 only; compare candidate methods';audit['features']=E;audit['trained_algorithms']=a.algorithms;audit['threshold']=next(x['임계값'] for x in valid if x['모델']=='E LightGBM');audit['versions']={'python':platform.python_version(),'lightgbm':lgb.__version__,'pandas':pd.__version__};te.loc[te.date.eq(te.date.max())].to_csv(out/'replay_day.csv',index=False,encoding='utf-8-sig');audit['hashes']={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['fixed_stats.csv','E_LightGBM.txt','validation_results.csv','results.csv','matched_results.csv','replay_day.csv']};(out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8');print('COMPLETE',audit,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for k in ['history','labels','forecast','holidays','observations','stations','v2zip','output']:p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--threads',type=int,default=4);p.add_argument('--algorithms',nargs='+',choices=['LightGBM','로지스틱','랜덤포레스트'],default=['LightGBM','로지스틱','랜덤포레스트']);a=p.parse_args();assert 'LightGBM' in a.algorithms and not a.output.exists();e,deploy,match,audit=build(a);train(e,deploy,match,a,audit)
