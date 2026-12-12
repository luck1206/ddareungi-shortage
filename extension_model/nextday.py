"""E-only compatibility module: shared helpers extracted from the original web nextday.py.
The original D inference module stays unchanged in the distributed web ZIP.
"""
from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parent
KST=ZoneInfo('Asia/Seoul')
HOURS=[f'{h:02}' for h in range(7,11)]
WIDE=[f'{v}_{h}' for v in ['temperature','precipitation','rain_probability'] for h in HOURS]

def now_kst(): return datetime.now(KST)
def tomorrow(now=None): return ((now or now_kst()).date()+timedelta(days=1)).isoformat()
def cutoff(day): return datetime.combine(date.fromisoformat(day)-timedelta(days=1),datetime.min.time(),KST)+timedelta(hours=18)
def expected_issue(day): return pd.Timestamp(day)-pd.Timedelta(hours=7)
def records(d): return json.loads(d.to_json(orient='records',force_ascii=False,double_precision=15))
