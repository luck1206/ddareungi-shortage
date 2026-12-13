"""Run from the program folder: python verify_f.py. Writes a report only on PASS."""
import json, os, tempfile
from pathlib import Path
from f_replay import load, ROOT, INPUTS, missing_files

if __name__=='__main__':
    try:
        if missing_files(): raise FileNotFoundError('공식 파일 미연결: '+', '.join(missing_files()))
        report=load().verify_year()
        fd,tmp=tempfile.mkstemp(dir=ROOT,suffix='.tmp')
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
            os.replace(tmp,ROOT/'validation_report.json')
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        print(json.dumps(report,ensure_ascii=False,indent=2))
    except Exception as exc:
        print(f'검증 실패 또는 미실행: {exc}')
        raise SystemExit(1)
