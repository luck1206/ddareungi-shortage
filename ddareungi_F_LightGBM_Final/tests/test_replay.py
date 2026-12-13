"""Synthetic-only tests: no official model is manufactured or distributed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import lightgbm as lgb
import pytest
from f_replay import FEATURES, SETTINGS, MODEL, Replay, check_model, normalize


def fixture():
    rng=np.random.default_rng(42);n=120
    x=pd.DataFrame(rng.random((n,len(FEATURES))),columns=FEATURES)
    x['dow']=3;x['month']=7;x['is_weekend']=0;x['is_holiday']=0
    x['y_d7']=rng.integers(0,2,n);x['docks']=rng.integers(5,30,n)
    x['stock17_d1']=rng.integers(0,20,n);x['rent_d1']=rng.integers(0,50,n)
    x['fcst_pop']=rng.integers(0,101,n);x.loc[0,'fcst_pop']=np.nan
    y=((x.short_rate_all+x.short_rate_dow+(x.stock17_d1<5)*.4)>1.1).astype(int)
    model=lgb.LGBMClassifier(**SETTINGS,verbosity=-1,n_jobs=2).fit(x,y)
    check_model({'model':model,'features':FEATURES})
    d=x.assign(station_id=[str(90000+i) for i in range(n)],date='2025-07-17',y=y,lat=37.55+rng.random(n)*.08,lon=126.9+rng.random(n)*.12,gu='마포구',nx=59,ny=126,base_time=1700)
    d.loc[1,'lat']=np.nan
    ref=d[['station_id','date','y']].copy();ref[MODEL]=model.predict_proba(x)[:,1]
    return model,d,ref


def test_exact_and_shap():
    m,d,r=fixture();p=Replay(m,d,r,{'F_LightGBM.joblib':'test-only'}).day('2025-07-17')
    assert p['reference_match'] and p['max_score_difference']<=1e-10
    assert p['scored_count']==120 and p['missing_input_rows']==1
    assert len(p['stations'])==120 and sum(s['lat'] is None for s in p['stations'])==1
    for s in p['stations']:
        assert len(s['explanation']['features'])==15
        assert abs(s['raw_score']-s['explanation']['base']-sum(s['explanation']['features'].values()))<1e-8
    assert [s['score'] for s in p['stations']]==sorted([s['score'] for s in p['stations']],reverse=True)


def test_wrong_reference():
    m,d,r=fixture();r.loc[0,MODEL]=0 if r.loc[0,MODEL]>.5 else 1
    with pytest.raises(ValueError,match='점수 불일치'):Replay(m,d,r).day('2025-07-17')


def test_duplicate_and_label():
    m,d,r=fixture()
    with pytest.raises(ValueError,match='중복'):Replay(m,pd.concat([d,d.iloc[:1]]),r)
    r.loc[0,'y']=1-r.loc[0,'y']
    with pytest.raises(ValueError,match='정답이 불일치'):Replay(m,d,r)


def test_wrong_model_order():
    m,d,r=fixture()
    with pytest.raises(ValueError,match='피처 순서'):check_model({'model':m,'features':FEATURES[::-1]})


def test_date_reject():
    m,d,r=fixture()
    with pytest.raises(ValueError,match='2025년'):Replay(m,d,r).day('2026-01-01')


def test_two_stage_prediction_evaluation():
    from f_replay import prediction_view
    m,d,r=fixture(); rep=Replay(m,d,r)
    with pytest.raises(ValueError,match='먼저 실행'):rep.assessment('2025-07-17')
    internal=rep.day('2025-07-17'); public=prediction_view(internal)
    assert 'actual_positives' not in public and 'top_hits' not in public
    assert all('y' not in s for s in public['stations'])
    assert all('y' in s for s in internal['stations'])
    evaluation=rep.assessment('2025-07-17')
    assert evaluation['scored_count']==120
    assert sum(evaluation[k] for k in ['TP','FP','FN','TN'])==120
    assert evaluation['top_hits']==internal['top_hits']
    assert {s['station_id']:s['y'] for s in evaluation['labels']}=={s['station_id']:s['y'] for s in internal['stations']}


def test_baseline_excludes_current_future_and_fill():
    from f_replay import official_baseline
    d=pd.DataFrame({'station_id':['1','1','1','1','2'],'date':['2023-01-01','2024-01-01','2025-01-01','2025-01-02','2025-01-01'],'y':[1,0,1,0,0]})
    rate=official_baseline(d)
    assert rate.tolist()==[1,1,.5,2/3,1]
    d.loc[2,'y']=0
    assert official_baseline(d).iloc[2]==.5


def test_names_check_location_and_district():
    from f_replay import name_lookup
    from types import SimpleNamespace
    n={'123':{'station_name':'테스트 명칭','gu':'마포구','lat':37.55,'lon':126.95,'metadata_snapshot':'2025-06'}}
    d=SimpleNamespace(station_id='123',gu='마포구',lat=37.55,lon=126.95)
    assert name_lookup(d,n)==('테스트 명칭','2025-06 스냅샷')
    d.lat=37.7
    assert name_lookup(d,n)==('대여소 123','명칭 미확인')


def test_baseline_view_and_order():
    from f_replay import prediction_view
    m,d,r=fixture()
    d['_b0']=np.arange(len(d))/len(d)
    rep=Replay(m,d,r)
    raw=rep.day('2025-07-17');pub=prediction_view(raw)
    assert 'baseline' not in pub
    e=rep.assessment('2025-07-17')
    assert e['baseline']['threshold']==.2
    assert e['baseline']['order']==d.station_id.tolist()[::-1]
    assert len(e['baseline']['order'])==len(d)
