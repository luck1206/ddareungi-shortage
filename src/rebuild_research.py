"""Independent historical A-D rebuild; use a new output directory."""
import argparse, io, json, platform, re, zipfile
from pathlib import Path
import joblib, lightgbm, numpy as np, pandas as pd, sklearn
from pyproj import Proj
from src.train import EXPERIMENTS, make_models
from src.evaluate import evaluate, pick_threshold
KEY=['station_id','date']
# Publication dates recorded in team v2 archive; not independently verified.
PUB={'2022-06':'2022-07-11','2022-12':'2023-01-28','2023-06':'2023-07-28','2023-12':'2024-02-13','2024-06':'2024-07-12','2024-12':'2025-01-16','2025-06':'2025-07-28'}
P=Proj(proj='lcc',lat_1=30,lat_2=60,lat_0=38,lon_0=126,R=6371008.77,units='m')

def unique(d,k=KEY):
    if d[k].isna().any().any() or d.duplicated(k).any(): raise ValueError(f'Bad key: {k}')
    return d

def dated(d):
    d['date']=pd.to_datetime(d.date,errors='raise').dt.normalize()
    return d

def station_frame(raw,snap):
    ids=pd.to_numeric(raw.iloc[:,0],errors='coerce');raw=raw.loc[ids.notna()].copy();ids=ids.loc[raw.index]
    if not (ids%1==0).all():raise ValueError('Noninteger station ID')
    xy=raw.iloc[:,[4,5]].apply(pd.to_numeric,errors='coerce')
    caps=raw.iloc[:,[7,8]].apply(pd.to_numeric,errors='coerce').sum(axis=1,min_count=1)
    f=unique(pd.DataFrame({'station_id':ids.astype('int64'),'docks':caps,'lat':xy.iloc[:,0],'lon':xy.iloc[:,1],'gu':raw.iloc[:,2],'station_name':raw.iloc[:,1]}),['station_id'])
    f=f.loc[f.lat.between(37.3,37.8)&f.lon.between(126.6,127.3)&f.docks.gt(0)].copy()
    x,y=P(f.lon.to_numpy(),f.lat.to_numpy());f['nx']=np.floor(x/5000+43+.5).astype('int64');f['ny']=np.floor(y/5000+136+.5).astype('int64');f['snapshot']=snap
    return f

def metadata(folder,v2zip):
    with zipfile.ZipFile(v2zip) as z:
        frames=[station_frame(pd.read_csv(io.BytesIO(z.read('ml_pipeline_v2/source_metadata/stations_2022_06.csv')),encoding='cp949',header=None),'2022-06'),station_frame(pd.read_excel(io.BytesIO(z.read('ml_pipeline_v2/source_metadata/stations_2022_12.xlsx')),header=None),'2022-12')]
    for path in sorted(folder.glob('*.xlsx')):
        m=re.search(r'(?:20)?(23|24|25)\s*\.\s*(0?6|12)\s*월',path.name)
        if m:
            snap=f'20{m.group(1)}-{int(m.group(2)):02d}'
            if snap in PUB:frames.append(station_frame(pd.read_excel(path,header=None),snap))
    f=unique(pd.concat(frames,ignore_index=True),['snapshot','station_id'])
    if set(f.snapshot)!=set(PUB):raise ValueError('Snapshot missing')
    return f

def labels(path):
    cols=KEY+[f'stock_min_{h}' for h in range(7,11)]+['new_10','old_10']
    x=unique(dated(pd.read_parquet(path,columns=cols) if path.suffix=='.parquet' else pd.read_csv(path,usecols=cols)))
    s=x[cols[2:6]];ok=s.notna().all(axis=1)
    if not x.new_10.notna().equals(ok) or not x.old_10.notna().equals(ok):raise ValueError('Label completeness mismatch')
    x=x.loc[ok].copy();s=s.loc[ok]
    if not (x.new_10.eq((s.iloc[:,0]>=3)&(s.iloc[:,1:].min(axis=1)<=2)).all() and x.old_10.eq(s.min(axis=1)<=2).all()):raise ValueError('Label mismatch')
    x['y']=x.new_10.astype('int8');return x[KEY+['y']].copy()

def weather(path):
    f=unique(dated(pd.read_csv(path)),['date','nx','ny']);cols=[[f'{v}_{h:02d}' for h in range(7,11)] for v in ['temperature','precipitation','rain_probability']];flat=sum(cols,[])
    ok=pd.to_datetime(f.forecast_issued_at,errors='raise').eq(f.date-pd.Timedelta(days=1)+pd.Timedelta(hours=17))
    ok &= np.isfinite(f[flat]).all(axis=1)&f[flat].ne(-99).all(axis=1)&f[cols[1]].ge(0).all(axis=1)&f[cols[2]].ge(0).all(axis=1)&f[cols[2]].le(100).all(axis=1)
    f=f.loc[ok].copy();f['fcst_temp']=f[cols[0]].mean(axis=1);f['fcst_rain']=f[cols[1]].sum(axis=1);f['fcst_pop']=f[cols[2]].max(axis=1);f['base_time']=1700
    return f[['date','nx','ny','fcst_temp','fcst_rain','fcst_pop','base_time']]

def rain_days(folder):
    files=sorted(folder.glob('*실제 관측*.xls'))
    if len(files)!=3:raise ValueError('Three ASOS files required')
    a=pd.concat([pd.read_csv(f,sep=None,engine='python',encoding='cp949') for f in files],ignore_index=True);a['t']=pd.to_datetime(a['일시'],format='mixed',errors='raise')
    if not a['지점'].eq(108).all() or a.t.duplicated().any():raise ValueError('ASOS station/time mismatch')
    a=a.loc[a.t.dt.hour.isin([8,9,10])].copy();a['date']=a.t.dt.normalize();a['mm']=pd.to_numeric(a['강수량(mm)'],errors='raise').fillna(0)
    if a.mm.lt(0).any():raise ValueError('Negative rain')
    q=a.groupby('date').mm.agg(['size','sum']);q=q.loc[q['size']==3];return q['sum'].ge(1).astype('int8').rename('rain').reset_index()

def retention(h,rain,hol,y):
    r=h[KEY+['rent_d1']].dropna().rename(columns={'rent_d1':'rent'}).copy();r.date-=pd.Timedelta(days=1);r=r.merge(rain,on='date',validate='many_to_one');r=r.loc[(r.date.dt.dayofweek<5)&~r.date.isin(hol)].sort_values(KEY).copy()
    r['rn']=r.groupby('station_id').rain.cumsum();r['dn']=(1-r.rain).groupby(r.station_id).cumsum();r['rs']=(r.rent*r.rain).groupby(r.station_id).cumsum();r['ds']=(r.rent*(1-r.rain)).groupby(r.station_id).cumsum()
    raw=((r.rs/r.rn)/(r.ds/r.dn)).where((r.rn>=1)&(r.dn>=2)).replace([np.inf,-np.inf],np.nan)
    day=r.groupby('date').agg(rain=('rain','first'),s=('rent','sum'),n=('rent','size'));g=((day.s*day.rain).cumsum()/(day.n*day.rain).cumsum())/((day.s*(1-day.rain)).cumsum()/(day.n*(1-day.rain)).cumsum());g=r.date.map(g.replace([np.inf,-np.inf],np.nan))
    r['retention']=((r.rn*raw+10*g)/(r.rn+10)).where(raw.notna(),g);r=r[KEY+['retention']].rename(columns={'date':'retention_asof'})
    d=pd.merge_asof(y[KEY].sort_values('date'),r.sort_values('retention_asof'),left_on='date',right_on='retention_asof',by='station_id',direction='backward',allow_exact_matches=False)
    if not (d.retention_asof.isna()|d.retention_asof.lt(d.date)).all():raise ValueError('Retention leakage')
    return d

def build(a):
    h=unique(dated(pd.read_csv(a.history,dtype={'station_id':'int64'}).rename(columns={'morning_rentals_d1':'rent_d1','morning_rentals_d7':'rent_d7','stock_17_d1':'stock17_d1'})))[KEY+['rent_d1','rent_d7','stock17_d1']]
    prev=h[KEY+['rent_d1']].dropna().copy();prev.date+=pd.Timedelta(days=6);cross=h[KEY+['rent_d7']].dropna().merge(prev,on=KEY,validate='one_to_one')
    if not cross.rent_d1.eq(cross.rent_d7).all():raise ValueError('Rental lag mismatch')
    y=labels(a.labels);rain=rain_days(a.observations);hol=pd.to_datetime(pd.read_csv(a.holidays).query("isHoliday == 'Y'").date).unique();m=metadata(a.stations,a.v2zip)
    avail=sorted((pd.Timestamp(d)+pd.Timedelta(days=1),s) for s,d in PUB.items());snap={d:max(v for v in avail if v[0]<=d-pd.Timedelta(days=1))[1] for d in pd.date_range('2023-01-01','2025-12-31')}
    y7=y[KEY+['y']].rename(columns={'y':'y_d7'});y7.date+=pd.Timedelta(days=7)
    d=y.merge(h,on=KEY,how='left',validate='one_to_one').merge(y7,on=KEY,how='left',validate='one_to_one');d['snapshot']=d.date.map(snap);d=d.merge(m,on=['station_id','snapshot'],how='left',validate='many_to_one')
    check=m.merge(unique(pd.read_csv(a.grid),['station_id']),on='station_id',suffixes=('','_shared'));mismatch=int((check.nx.ne(check.nx_shared)|check.ny.ne(check.ny_shared)).sum())
    f=weather(a.forecast);d=d.merge(f,on=['date','nx','ny'],how='left',validate='many_to_one');d=d.merge(retention(h,rain,hol,y),on=KEY,validate='one_to_one')
    d['dow']=d.date.dt.dayofweek;d['month']=d.date.dt.month;d['is_weekend']=d.dow.ge(5).astype('int8');d['is_holiday']=d.date.isin(hol).astype('int8');p=d.fcst_pop/100;d['ret_x_pop']=d.retention*p;d['drop_x_pop']=(1-d.retention)*p
    feats=EXPERIMENTS['D'];good=np.isfinite(d[feats]).all(axis=1)&d.base_time.eq(1700)
    audit={'label_rows':len(y),'label_positives':int(y.y.sum()),'history_rows':len(h),'rental_lag_crosscheck_rows':len(cross),'rental_lag_mismatches':0,'valid_forecast_rows':len(f),'complete_asos_days':len(rain),'snapshot_grid_crosscheck_rows':len(check),'snapshot_grid_mismatches':mismatch,'missing_features':d[feats].isna().sum().to_dict(),'excluded_rows':int((~good).sum())}
    print(json.dumps(audit,ensure_ascii=False),flush=True);return d.loc[good].copy(),audit

def train(d,a,audit):
    out=a.output;models=out/'models';models.mkdir(parents=True,exist_ok=False)
    tr=d[d.date<'2024-01-01'];va=d[(d.date>='2024-01-01')&(d.date<'2025-01-01')];te=d[d.date>='2025-01-01']
    if any(x.y.nunique()!=2 for x in (tr,va,te)):raise ValueError('Bad time split')
    vrows=[];trows=[]
    for exp,feats in EXPERIMENTS.items():
        for name,model in make_models().items():
            if name not in a.algorithms:continue
            if name=='LightGBM':model.set_params(n_jobs=a.threads)
            if name=='랜덤포레스트':model.set_params(randomforestclassifier__n_jobs=a.threads)
            print('TRAIN',exp,name,flush=True);model.fit(tr[feats],tr.y)
            v=va[KEY+['y']].assign(score=model.predict_proba(va[feats])[:,1]);t=te[KEY+['y']].assign(score=model.predict_proba(te[feats])[:,1]);th=pick_threshold(v)
            for rows,frame in [(vrows,v),(trows,t)]:
                row=evaluate(frame,f'{exp} {name}',threshold=th);row['실험']=exp;rows.append(row)
            joblib.dump({'model':model,'features':feats},models/f'{exp}_{name}.joblib')
            if name=='LightGBM':model.booster_.save_model(str(models/f'{exp}_{name}.txt'))
            print('VALID',vrows[-1]['PR-AUC'],'TEST',trows[-1]['PR-AUC'],flush=True)
    v=pd.DataFrame(vrows);t=pd.DataFrame(trows);v.to_csv(out/'validation_results.csv',index=False,encoding='utf-8-sig');t.to_csv(out/'results.csv',index=False,encoding='utf-8-sig')
    choice=v[v['실험'].isin(['C','D'])].sort_values(['PR-AUC','F1','모델'],ascending=[False,False,True]).iloc[0]
    audit['selection']='highest validation AP among C/D actually trained; F1 then name tie-break';audit['selected']=choice['모델'];audit['versions']={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'lightgbm':lightgbm.__version__,'joblib':joblib.__version__};audit['year_counts']={str(k):{'rows':int(len(g)),'positive':int(g.y.sum())} for k,g in d.groupby(d.date.dt.year)}
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8');day=te.date.max();te.loc[te.date.eq(day)].to_csv(out/'replay_day.csv',index=False,encoding='utf-8-sig');print('SELECTED',choice['모델'],'REPLAY',day,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['history','labels','forecast','grid','holidays','observations','stations','v2zip','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--algorithms',nargs='+',choices=['LightGBM','로지스틱','랜덤포레스트'],default=['LightGBM']);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    if a.output.exists():raise FileExistsError('Use a new output directory')
    d,audit=build(a);train(d,a,audit)

if __name__=='__main__':main()
