"""Official F model inference only. No training or substitution in the web app."""
from datetime import date, timedelta
from pathlib import Path
import hashlib
import json
import threading

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / 'inputs'
MODEL = 'F_LightGBM'
FEATURES = ['dow','month','is_weekend','is_holiday','docks','rent_d1','rent_d7','y_d7',
            'stock17_d1','fcst_temp','fcst_rain','fcst_pop','retention','short_rate_dow','short_rate_all']
KEY = ['station_id', 'date']
THRESHOLD = .65
TOL = 1e-10
REFERENCE = '2e67521ad08ed7a6a7abdbc3b6e8a9b19aa70075'
FILES = ('F_LightGBM.joblib','final_table.parquet','pred_test.parquet')
COLUMNS = KEY + ['y','lat','lon','gu','nx','ny','base_time'] + FEATURES
SETTINGS = {'n_estimators':300,'learning_rate':.05,'num_leaves':31,'is_unbalance':True,'random_state':42}


def checked_day(value):
    day = date.fromisoformat(value)
    if day.year != 2025 or value != day.isoformat():
        raise ValueError('2025년 평가 날짜만 선택할 수 있습니다.')
    return day


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def missing_files(root=INPUTS):
    return [name for name in FILES if not (root/name).is_file()]


def normalize(df):
    import pandas as pd
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], errors='raise').dt.strftime('%Y-%m-%d')
    if df['date'].isna().any(): raise ValueError('날짜 결측 오류')
    df = df[df.date.str.startswith('2025-', na=False)].copy()
    df['station_id'] = df['station_id'].astype('string').str.strip()
    if df.empty or df[KEY].isna().any().any() or df.station_id.eq('').any() or df.duplicated(KEY).any():
        raise ValueError('평가 데이터의 날짜/대여소 키가 비어 있거나 중복되었습니다.')
    if not df.y.isin([0,1]).all():
        raise ValueError('공식 평가 정답이 0/1 형식이 아닙니다.')
    return df


def check_model(saved):
    import lightgbm as lgb
    model = saved['model']
    if (not isinstance(model, lgb.LGBMClassifier) or list(saved['features']) != FEATURES
            or list(model.feature_name_) != FEATURES or list(model.classes_) != [0,1]):
        raise ValueError('공식 F 모델의 피처 순서 또는 클래스와 일치하지 않습니다.')
    params = model.get_params()
    if any(params.get(k) != v for k,v in SETTINGS.items()):
        raise ValueError('공식 F 학습 설정과 일치하지 않습니다.')
    return model


def align(table, reference):
    """Use saved predictions only as verification, never as features."""
    import numpy as np
    # Keep official final_table row order; nlargest uses input order on ties.
    ref = reference.rename(columns={'y':'y_ref',MODEL:'reference_score'})
    merged = table.merge(ref[KEY+['y_ref','reference_score']],on=KEY,how='outer',
                         sort=False,validate='one_to_one',indicator=True)
    if len(merged)!=len(table) or not merged._merge.eq('both').all() or not merged.y.eq(merged.y_ref).all():
        raise ValueError('공식 입력과 예측표의 날짜·대여소·정답이 불일치합니다.')
    # pandas outer merge may sort keys; realign explicitly.
    merged = table.merge(ref[KEY+['reference_score']], on=KEY,how='left',sort=False,validate='one_to_one')
    s = merged.reference_score.to_numpy(dtype=float)
    if not np.isfinite(s).all() or not ((s>=0)&(s<=1)).all():
        raise ValueError('공식 예측표의 위험 점수 오류')
    return merged


def input_matrix(d):
    import numpy as np
    import pandas as pd
    x = d[FEATURES].apply(pd.to_numeric,errors='raise').astype(float)
    if np.isinf(x.to_numpy()).any():
        raise ValueError('무한대 입력값')
    for k in ('short_rate_dow','short_rate_all'):
        if not x[k].dropna().between(0,1).all(): raise ValueError(f'비율 범위 오류: {k}')
    for k in ('y_d7','is_holiday'):
        if not x[k].dropna().isin([0,1]).all(): raise ValueError(f'이진 변수 오류: {k}')
    if not x.fcst_pop.dropna().between(0,100).all() or not x.fcst_rain.dropna().ge(0).all():
        raise ValueError('예보 강수량/강수확률 범위 오류')
    if not d.base_time.dropna().eq(1700).all(): raise ValueError('17시 발표 예보가 아닙니다.')
    dt = pd.to_datetime(d.date)
    if not (x.dow.eq(dt.dt.dayofweek)&x.month.eq(dt.dt.month)&x.is_weekend.eq((dt.dt.dayofweek>=5).astype(int))).all():
        raise ValueError('날짜 파생 피처 오류')
    return x


def score_and_compare(model, d):
    import numpy as np
    x = input_matrix(d)
    score = model.predict_proba(x)[:,1]
    ref = d.reference_score.to_numpy(dtype=float)
    diff = np.abs(score-ref)
    if not np.isfinite(score).all() or not ((score>=0)&(score<=1)).all(): raise ValueError('모델 점수 오류')
    if not np.all(diff<=TOL):
        raise ValueError(f'공식 예측 점수 불일치: {int((diff>TOL).sum()):,}행, 최대 오차 {diff.max():.6g}')
    if not np.array_equal(score>=THRESHOLD,ref>=THRESHOLD): raise ValueError('공식 분류 결과 불일치')
    return x,score,float(diff.max())


def records(frame):
    return json.loads(frame.to_json(orient='records',force_ascii=False,double_precision=15))


def prediction_view(payload):
    """Only forecast-time information leaves the prediction endpoint.

    Saved labels and scores remain on the server for consistency checks after
    inference. Do not mutate the cached internal payload.
    """
    out = {k:v for k,v in payload.items() if k not in ('stations','top_hits','actual_positives','baseline')}
    out['stations'] = [{k:v for k,v in row.items() if k != 'y'} for row in payload['stations']]
    return out


def official_baseline(table):
    """B0 exactly as src/baseline.py: shift(1), expanding mean, 2023 fill.
    Called on the complete official table, before filtering to 2025.
    Do not substitute the F feature short_rate_all (different min_periods).
    """
    import pandas as pd
    t = table[KEY+['y']].copy()
    t['date'] = pd.to_datetime(t.date, errors='raise').dt.strftime('%Y-%m-%d')
    if t[KEY].isna().any().any() or t.duplicated(KEY).any() or not t.y.isin([0,1]).all():
        raise ValueError('B0 원본 키 결측·중복 또는 정답 오류')
    train = t.date.lt('2024-01-01')
    if not train.any():
        return None  # test fixture or incomplete history: never invent scores
    ordered=t.sort_values(KEY)
    score=ordered.groupby('station_id')['y'].transform(lambda x:x.shift(1).expanding().mean())
    return score.fillna(t.loc[train,'y'].mean()).reindex(t.index)


def name_lookup(row, names):
    """Presentation only. Match metadata by ID, district and coordinates (<= ~50 m)."""
    import math
    key=str(row.station_id)
    n=names.get(key)
    if isinstance(n,dict):
        try:
            distance=math.hypot((float(row.lat)-float(n['lat']))*111000,
                                (float(row.lon)-float(n['lon']))*88000)
            if row.gu==n['gu'] and distance<=50 and n['station_name']:
                return n['station_name'],n['metadata_snapshot']+' 스냅샷'
        except (ValueError,TypeError,KeyError): pass
    return '대여소 '+key,'명칭 미확인'


def baseline_assessment(rows):
    """Rows are in stable official B0 score order, same day/population as F."""
    import numpy as np
    from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score
    if not rows:return None
    y=np.array([r['y'] for r in rows],dtype=int)
    score=np.array([r['score'] for r in rows],dtype=float)
    pred=(score>=.2).astype(int)  # fixed official 2024-selected B0 threshold
    return {'threshold':.2,'PR-AUC':float(average_precision_score(y,score)) if y.any() else None,
            'F1':float(f1_score(y,pred,zero_division=0)), 'Precision':float(precision_score(y,pred,zero_division=0)),
            'Recall':float(recall_score(y,pred,zero_division=0)) if y.any() else None,
            'order':[r['station_id'] for r in rows]}


class Replay:
    def __init__(self, model, table, reference, hashes=None, names=None):
        self.model = model
        if '_b0' not in table:
            b0=official_baseline(table)
            if b0 is not None:
                # Drop earlier rows after deriving B0, reduce peak memory.
                table=table.loc[table.date.astype(str).str.startswith('2025-')].copy()
                table['_b0']=b0.reindex(table.index)
                del b0
        self.data = align(normalize(table),normalize(reference))
        self.hashes = hashes or {}
        self.names = names or {}
        self.dates = sorted(self.data.date.unique().tolist())
        self.cache = {}
        self.lock = threading.RLock()

    def day(self,value):
        import numpy as np
        import pandas as pd
        day = checked_day(value)
        with self.lock:
            if value in self.cache: return self.cache[value]
            d = self.data.loc[self.data.date.eq(value)].copy()
            if d.empty: raise ValueError('선택 날짜에 공식 평가 행이 없습니다.')
            x, score, max_diff = score_and_compare(self.model,d)
            raw = self.model.booster_.predict(x,raw_score=True,num_threads=2)
            contrib = self.model.booster_.predict(x,pred_contrib=True,num_threads=2)
            if (contrib.shape != (len(d),len(FEATURES)+1) or not np.isfinite(contrib).all()
                    or not np.allclose(contrib.sum(axis=1),raw,rtol=1e-8,atol=1e-8)):
                raise ValueError('TreeSHAP 합 검증 실패')
            d['score']=score;d['prediction']=(score>=THRESHOLD).astype(int);d['raw_score']=raw
            d['explanation']=[{'base':float(row[-1]),'features':dict(zip(FEATURES,map(float,row[:-1])))} for row in contrib]
            # Missing coordinates are kept in ranking, not invented on the map.
            for k,lo,hi in [('lat',37.3,37.8),('lon',126.6,127.3)]:
                d[k]=pd.to_numeric(d[k],errors='coerce').where(lambda a:a.between(lo,hi))
            # Names are display metadata, not model input or historical claims.
            display=[name_lookup(row,self.names) for row in d.itertuples(index=False)]
            d['station_name']=[v[0] for v in display]
            d['name_source']=[v[1] for v in display]
            baseline = []
            if '_b0' in d:
                baseline = records(d[['station_id','y','_b0']].rename(columns={'_b0':'score'}).sort_values('score',ascending=False,kind='stable'))
            d['gu']=d.gu.fillna('자치구 미확인')
            d=d.sort_values('score',ascending=False,kind='stable').reset_index(drop=True)
            d['rank']=np.arange(1,len(d)+1);top=d.head(50)
            # Compare the actual rounded official top-50 list if this is the published reference day.
            if value=='2025-07-16':
                source=pd.read_csv(ROOT/'reference/priority_2025-07-16.csv',dtype={'station_id':str})
                if (list(top.station_id)!=list(source.station_id) or not np.array_equal(top.y,source.y)
                        or not np.allclose(top.score,source.score,rtol=0,atol=.00050001)):
                    raise ValueError('공식 7월 16일 상위 50 기록과 불일치')
            cols=KEY+['station_name','name_source','gu','lat','lon','nx','ny','rank','score','prediction','raw_score','y','explanation']+FEATURES
            payload={'mode':'replay','model':MODEL,'date':value,'cutoff_kst':f'{day-timedelta(days=1)} 18:00',
                     'threshold':THRESHOLD,'features':FEATURES,'scored_count':len(d),'top_count':len(top),
                     'top_hits':int(top.y.sum()),'actual_positives':int(d.y.sum()),'reference_match':True,
                     'max_score_difference':max_diff,'missing_input_rows':int(x.isna().any(axis=1).sum()),
                     'artifact_sha256':self.hashes,'reference_commit':REFERENCE,'stations':records(d[cols]),
                     'baseline':baseline,'named_count':int(d.name_source.ne('명칭 미확인').sum())}
            if len(self.cache)>=3: self.cache.pop(next(iter(self.cache)))
            self.cache[value]=payload
            return payload

    def assessment(self, value):
        """Reveal evaluation labels only after successful inference for the day."""
        import numpy as np
        from sklearn.metrics import average_precision_score, confusion_matrix
        checked_day(value)
        with self.lock:
            if value not in self.cache:
                raise ValueError('해당 날짜의 F 모델 예측을 먼저 실행하세요.')
            payload = self.cache[value]
            rows = payload['stations']
            y = np.array([s['y'] for s in rows], dtype=int)
            p = np.array([s['prediction'] for s in rows], dtype=int)
            scores = np.array([s['score'] for s in rows], dtype=float)
            tn, fp, fn, tp = map(int, confusion_matrix(y,p,labels=[0,1]).ravel())
            ratio = lambda a,b: float(a/b) if b else None
            return {'date': value, 'model': MODEL, 'threshold': THRESHOLD,
                    'scored_count': len(rows), 'top_count': payload['top_count'],
                    'top_hits': payload['top_hits'], 'actual_positives': int(y.sum()),
                    'predicted_positives': int(p.sum()), 'TP':tp,'FP':fp,'FN':fn,'TN':tn,
                    'Precision':ratio(tp,tp+fp), 'Recall':ratio(tp,tp+fn),
                    'F1':ratio(2*tp,2*tp+fp+fn),
                    'PR-AUC':float(average_precision_score(y,scores)) if y.any() else None,
                    'Top50_Precision':ratio(payload['top_hits'],payload['top_count']),
                    'Top50_Recall':ratio(payload['top_hits'],int(y.sum())),
                    'artifact_sha256':payload['artifact_sha256'],
                    'labels':[{'station_id':s['station_id'],'y':s['y']} for s in rows],
                    'baseline':baseline_assessment(payload.get('baseline',[]))}

    def verify_year(self):
        """Full-year inference and metric reproduction; no SHAP for all million rows."""
        import numpy as np
        import pandas as pd
        from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, confusion_matrix
        d=self.data.copy();scores=[];max_diff=0
        for i in range(0,len(d),100000):
            _,s,err=score_and_compare(self.model,d.iloc[i:i+100000]);scores.append(s);max_diff=max(max_diff,err)
        d['score']=np.concatenate(scores);p=(d.score>=THRESHOLD).astype(int);y=d.y.astype(int)
        tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
        prec=[];rec=[]
        for _,g in d.groupby('date',sort=False):
            top=g.nlargest(50,'score');hits=top.y.sum();prec.append(hits/len(top))
            if g.y.sum(): rec.append(hits/g.y.sum())
        out={'rows':len(d),'days':len(self.dates),'max_score_difference':max_diff,'TP':tp,'FP':fp,'FN':fn,'TN':tn,
             'PR-AUC':float(average_precision_score(y,d.score)),'F1':float(f1_score(y,p)),
             'Precision':float(precision_score(y,p,zero_division=0)),'Recall':float(recall_score(y,p,zero_division=0)),
             'Top50_Precision':float(np.mean(prec)),'Top50_Recall':float(np.mean(rec)),
             'reference_commit':REFERENCE,'artifact_sha256':self.hashes}
        expected={'rows':994511,'TP':67995,'FP':112009,'FN':46521,'TN':767986,
                  'PR-AUC':.4466355389284274,'F1':.4617343474127394,'Precision':.3777416057420946,
                  'Recall':.5937598239547313,'Top50_Precision':.5381564245810055,'Top50_Recall':.0841371043231052}
        for k,v in expected.items():
            if not np.isclose(out[k],v,rtol=0,atol=TOL):raise ValueError(f'2025년 공식 지표 불일치: {k}: {out[k]} vs {v}')
        self.day('2025-07-16')
        out['status']='PASS';return out


def load(root=INPUTS, progress=None):
    """Read official artifacts using Python file handles; identify failure stage."""
    def announce(stage):
        if progress: progress(stage)
    stage='라이브러리 불러오기'
    try:
        announce(stage)
        import joblib
        import pandas as pd
        import pyarrow.parquet as pq
        if missing_files(root): raise FileNotFoundError(', '.join(missing_files(root)))
        stage=FILES[0]; announce(stage)
        with (root/FILES[0]).open('rb') as f:
            model=check_model(joblib.load(f)) # trusted team artifact only
        stage=FILES[1]; announce(stage)
        with (root/FILES[1]).open('rb') as f:
            pf=pq.ParquetFile(f)
            schema=pf.schema_arrow.names
            cols=COLUMNS+(['station_name'] if 'station_name' in schema else [])
            table=pf.read(columns=cols,use_threads=False).to_pandas()
        stage=FILES[2]; announce(stage)
        with (root/FILES[2]).open('rb') as f:
            reference=pq.ParquetFile(f).read(columns=KEY+['y',MODEL],use_threads=False).to_pandas()
        stage='평가표 날짜 및 행 수 검사'; announce(stage)
        if len(reference)!=994511 or not pd.to_datetime(reference.date,errors='raise').dt.year.eq(2025).all():
            raise ValueError('공식 2025 평가표 994,511행과 기간이 일치하지 않습니다.')
        names={};name_path=root/'station_names.csv'
        if name_path.is_file():
            stage='station_names.csv'; announce(stage)
            n=pd.read_csv(name_path,dtype={'station_id':str})
            if n.station_id.isna().any() or n.station_id.duplicated().any():raise ValueError('대여소 이름 키 오류')
            names=n.set_index('station_id').to_dict('index')
        stage='파일 SHA-256 계산'; announce(stage)
        hashes={name:sha256(root/name) for name in FILES}
        stage='공식 입력 및 평가표 결합'; announce(stage)
        return Replay(model,table,reference,hashes,names)
    except ImportError:
        raise
    except Exception as exc:
        # Preserve the original type and traceback through explicit chaining.
        raise RuntimeError(f'{stage} 단계 실패: {type(exc).__name__}: {exc}') from exc
