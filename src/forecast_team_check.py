# -*- coding: utf-8 -*-
"""Read-only audit and optional POP comparison / 14h,11h forecast availability probe.
Run from the repository root. Input CSV may be supplied with --csv.
No existing weather CSV is changed. Results go to forecast_team_validation/.
"""
import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "interim" / "weather_forecast"
OUT = BASE / 'forecast_team_validation'
GRID_BY_X = {57:[125,126,127],58:[124,125,126,127],
             59:range(124,130),60:range(124,130),61:range(124,130),
             62:range(124,130),63:[125,126,127]}
GRIDS = [(x,y) for x,ys in GRID_BY_X.items() for y in ys]
HOURS = [7,8,9,10]
KEYS = {(h,x,y) for h in HOURS for x,y in GRIDS}
DAYS = pd.date_range('2023-01-01','2025-12-31')
VALS = ['temperature','precipitation','rain_probability']
URL = 'https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-dfs_shrt_grd'

def audit(path):
    df = pd.read_csv(path, encoding='utf-8-sig')
    required = ['date','hour','nx','ny','forecast_issued_at',*VALS]
    if not set(required).issubset(df):
        raise ValueError('필수 컬럼 누락: '+str(set(required)-set(df)))
    date = pd.to_datetime(df.date, format='%Y-%m-%d', errors='coerce')
    for c in ['hour','nx','ny',*VALS]:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    # Both timestamps are local KST labels in the collector, not independent server metadata.
    issued = pd.to_datetime(df.forecast_issued_at.astype(str).str.strip().str.slice(0,16), format='%Y-%m-%d %H:%M', errors='coerce')
    # Reject nonzero seconds or unexpected suffixes rather than silently truncating.
    valid_text = df.forecast_issued_at.astype(str).str.strip().str.fullmatch(r'\d{4}-\d{2}-\d{2} 17:00(?::00)?')
    # Parse other hours for distribution; the strict label check below still rejects them.
    any_time = df.forecast_issued_at.astype(str).str.strip().str.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::00)?')
    issued = issued.where(any_time)
    target = date + pd.to_timedelta(df.hour, unit='h')
    lead = (target-issued).dt.total_seconds()/3600
    pop = df.rain_probability
    value_bad = ~df[VALS].apply(lambda s: s.map(math.isfinite)).all(axis=1) | df[VALS].eq(-99).any(axis=1)
    value_bad |= ~df.temperature.between(-80,60) | ~df.precipitation.between(0,500) | ~pop.between(0,100)
    bad_time = (~valid_text) | (issued != date-pd.Timedelta(days=1)+pd.Timedelta(hours=17)) | ~lead.isin([14,15,16,17])
    df['_date'] = date
    df['_bad'] = value_bad | bad_time
    df['_lead'] = lead
    df['_issued'] = issued
    missing = []
    groups = {d:g for d,g in df.groupby('_date')}
    for d in DAYS:
        g = groups.get(d)
        if g is None:
            missing.append({'date':str(d.date()),'reason':'no_rows'})
        elif len(g)!=136 or set(zip(g.hour,g.nx,g.ny))!=KEYS or g._bad.any():
            missing.append({'date':str(d.date()),'reason':'invalid_rows_or_keys'})
    absent = pd.DataFrame(missing,columns=['date','reason'])
    absent.to_csv(OUT/'missing_or_invalid_dates.csv',index=False,encoding='utf-8-sig')
    issue_counts = issued.dt.strftime('%H:%M').fillna('INVALID').value_counts().sort_index()
    lead_counts = lead.value_counts(dropna=False).sort_index()
    pop_counts = pop.value_counts(dropna=False).sort_index()
    issue_counts.rename('rows').to_csv(OUT/'issue_distribution.csv',encoding='utf-8-sig')
    lead_counts.rename('rows').to_csv(OUT/'lead_distribution.csv',encoding='utf-8-sig')
    pop_counts.rename('rows').to_csv(OUT/'pop_distribution.csv',encoding='utf-8-sig')
    valid_pop = pop.between(0,100)
    off_step = valid_pop & ((pop/10 - (pop/10).round()).abs()>1e-8)
    unexpected_dates = ~date.isin(DAYS)
    summary = {'rows':len(df),'invalid_issue_or_lead_rows':int(bad_time.sum()),
               'invalid_weather_rows':int(value_bad.sum()),'invalid_or_outside_dates':int(unexpected_dates.sum()),
               'duplicate_keys':int(df.duplicated(['date','hour','nx','ny']).sum()),
               'pop_outside_or_missing':int((~valid_pop).sum()),'pop_not_multiple_of_10':int(off_step.sum()),
               'missing_or_invalid_days_by_year':{str(y):sum(r['date'].startswith(str(y)) for r in missing) for y in [2023,2024,2025]}}
    candidates = df[(df.nx==60)&(df.ny==127)&~df._bad & pop.between(10,90)]
    if not candidates.empty:
        summary['suggested_pop_target_date']=str(candidates.iloc[0]._date.date())
    (OUT/'audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n발표 시각 분포:\n',issue_counts.to_string(),'\n리드 타임 분포:\n',lead_counts.to_string(),'\nPOP 분포:\n',pop_counts.to_string())
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('\n검증 결과:',OUT)
    return df, absent

def compare_pop(df,path,target_date):
    day=pd.Timestamp(target_date)
    prev=day-pd.Timedelta(days=1)
    raw=path.read_bytes()
    for enc in ('utf-8-sig','cp949'):
        try: text=raw.decode(enc); break
        except UnicodeDecodeError: pass
    else: raise ValueError('포털 파일 인코딩 확인 필요')
    lines=text.splitlines()
    header=next((l for l in lines if 'location' in l.lower() and 'start' in l.lower()),'')
    loc=re.search(r'location\s*:\s*(\d+)\s*_\s*(\d+)',header,re.I)
    start=re.search(r'Start\s*:\s*(\d{8})',header,re.I)
    if not loc or not start or start.group(1)!=prev.strftime('%Y%m%d'):
        raise ValueError('1일치 발표일 파일인지 확인: header location / Start 불일치')
    x,y=map(int,loc.groups())
    if (x,y)!=(60,127): raise ValueError('격자 (60,127) 파일 필요')
    if not ('강수확률' in path.name or 'POP' in path.name.upper()):
        raise ValueError('강수확률(POP) 원본 파일명을 확인하세요.')
    vals=[]
    for l in lines:
        p=l.strip().split(',')
        if len(p)!=4: continue
        try: d,h,lead=int(p[0]),int(p[1]),int(p[2]); v=float(p[3])
        except ValueError: continue
        if d==prev.day and h==800 and lead in [14,15,16,17]: vals.append((lead-7,v))
    ref=pd.DataFrame(vals,columns=['hour','portal_pop'])
    api=df[(df._date==day)&(df.nx==x)&(df.ny==y)&~df._bad][['hour','rain_probability']]
    if len(ref)!=4 or set(ref.hour)!=set(HOURS) or len(api)!=4 or set(api.hour)!=set(HOURS):
        raise ValueError('양쪽 모두 07~10시의 4개 고유 값 필요')
    if not ref.portal_pop.between(0,100).all(): raise ValueError('포털 POP 결측/범위 오류')
    result=api.merge(ref,on='hour',validate='one_to_one').sort_values('hour')
    result['match']=(result.rain_probability-result.portal_pop).abs()<1e-8
    result.insert(0,'date',target_date)
    result['nx']=x; result['ny']=y
    result['issued_at']=prev.strftime('%Y-%m-%d')+' 17:00'
    result.to_csv(OUT/'pop_comparison.csv',index=False,encoding='utf-8-sig')
    print(result.to_string(index=False))
    print('일치:',int(result.match.sum()),'/ 4 (표본만 검증)')

class StopProbe(Exception): pass

def probe_grid(day,base,h,var,key):
    params={'tmfc':(day-pd.Timedelta(days=1)).strftime('%Y%m%d')+f'{base:02d}',
            'tmef':day.strftime('%Y%m%d')+f'{h:02d}','vars':var,'authKey':key}
    try: r=requests.get(URL,params=params,timeout=(10,45))
    except requests.RequestException: raise RuntimeError('network_error') from None
    if r.status_code in (401,403,429): raise StopProbe(f'HTTP {r.status_code}')
    if r.status_code!=200: raise RuntimeError(f'HTTP {r.status_code}')
    try: a=[float(v) for v in re.split(r'[,\s]+',r.text.strip()) if v]
    except ValueError: raise RuntimeError('non_numeric_response') from None
    if len(a)!=149*253: raise RuntimeError(f'grid_count_{len(a)}')
    vals=[a[(y-1)*149+x-1] for x,y in GRIDS]
    lo,hi={'TMP':(-80,60),'PCP':(0,500),'POP':(0,100)}[var]
    n=sum(math.isfinite(v) and lo<=v<=hi for v in vals)
    nationwide=sum(math.isfinite(v) and v!=-99 for v in a)
    return n,nationwide

def probe():
    load_dotenv(ROOT / '.env')
    key=(os.getenv('KMA_API_KEY') or '').strip()
    if not key: raise ValueError('저장소 루트의 .env에 KMA_API_KEY를 설정하세요.')
    report=[]
    path=OUT/'fallback_probe.csv'
    if path.exists():
        path=OUT/('fallback_probe_'+pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')+'.csv')
    for day in pd.date_range('2023-06-25','2023-07-01'):
        for base in (14,11):
            for h in HOURS:
                for var in ('TMP','PCP','POP'):
                    row={'date':str(day.date()),'issue_hour':base,'target_hour':h,'lead_hours':24-base+h,'variable':var}
                    stop=False
                    try:
                        n,total=probe_grid(day,base,h,var,key)
                        row.update(valid_grids=n,nationwide_nonmissing=total,status='ok' if n==34 else 'missing')
                    except StopProbe as e: row.update(status=str(e)); stop=True
                    except RuntimeError as e: row.update(status=str(e))
                    report.append(row)
                    pd.DataFrame(report).to_csv(path,index=False,encoding='utf-8-sig')
                    print(row,flush=True)
                    if stop: print('인증 또는 호출 제한: 중단. 기존 데이터 유지.'); return
                    time.sleep(.4)
    r=pd.DataFrame(report)
    s=r.groupby(['date','issue_hour']).status.agg(requests='size',valid_requests=lambda s:(s=='ok').sum()).reset_index()
    s['candidate_complete']=(s.requests==12)&(s.valid_requests==12)
    s.to_csv(path.with_name(path.stem+'_summary.csv'),index=False,encoding='utf-8-sig')
    print(s.to_string(index=False))
    print('대체 후보 검증만 수행. 기존 날씨 파일 수정 없음.')

def main():
    global OUT
    p=argparse.ArgumentParser()
    p.add_argument('--csv',type=Path,default=None)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--pop-file',type=Path)
    p.add_argument('--date',help='POP 예보 대상 날짜 YYYY-MM-DD')
    p.add_argument('--probe',action='store_true',help='누락 7일 14/11시 API 확인만 수행')
    a=p.parse_args(); OUT=a.out; OUT.mkdir(parents=True, exist_ok=True)
    if a.csv is None:
        full = BASE / "forecast_2023_2025.csv"
        a.csv = full if full.is_file() else BASE / "forecast_PARTIAL_2023_2025.csv"
    if a.probe: probe(); return
    df,_=audit(a.csv)
    if a.pop_file:
        if not a.date: p.error('--pop-file 사용 시 --date 필요')
        compare_pop(df,a.pop_file,a.date)
if __name__=='__main__': main()
