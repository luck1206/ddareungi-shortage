"""Run from the existing F v3 folder. Does not alter models or data."""
import sys, traceback, importlib, importlib.metadata
from pathlib import Path
from f_replay import INPUTS, FILES, sha256, load
EXPECTED={
 'F_LightGBM.joblib':'999dc1881261327bd53dbb88f1297cd42bfd0057a2af4a83a9f1af5b21e845b5',
 'final_table.parquet':'707b71bbca5e7a6e4bde58ea2936a35b910eac808794ede47897455f6a186f15',
 'pred_test.parquet':'802ef0daa98d7c1aabbbf0524989ef1808a119b17647e781793450b1f9ee9973'}
def main():
    print('Python:',sys.version, '\n실행 경로:',sys.executable,flush=True)
    failed=False
    for name in FILES:
        p=INPUTS/name
        try:
            h=sha256(p); ok=h==EXPECTED[name]; failed |= not ok
            print(f'[파일] {name}: {p.stat().st_size:,} bytes / SHA-256 {"일치" if ok else "불일치"}',flush=True)
        except Exception:
            failed=True; traceback.print_exc()
    for mod,dist in [('numpy','numpy'),('pandas','pandas'),('joblib','joblib'),('sklearn','scikit-learn'),('lightgbm','lightgbm'),('pyarrow.parquet','pyarrow')]:
        try:
            importlib.import_module(mod)
            print(f'[라이브러리] {dist}: {importlib.metadata.version(dist)}',flush=True)
        except Exception:
            failed=True; traceback.print_exc()
    if failed:
        print('[중단] 위 파일 또는 라이브러리 오류를 먼저 해결하세요.',flush=True);return 1
    try:
        replay=load(progress=lambda s:print('[로드]',s,flush=True))
        print('[로드 성공] 평가 행',len(replay.data),'날짜',len(replay.dates),flush=True)
        day=sys.argv[1] if len(sys.argv)>1 else '2025-07-15'
        p=replay.day(day)
        print('[예측 성공]',day,'대여소',p['scored_count'],'최대 오차',p['max_score_difference'],flush=True)
        return 0
    except Exception:
        traceback.print_exc();print('[실패] 위 Traceback 전체를 공유해 주세요.',flush=True);return 1
if __name__=='__main__':raise SystemExit(main())
