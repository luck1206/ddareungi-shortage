"""Local-only F replay server. The UI also works without ML dependencies."""
import csv, json, re, threading, math, traceback
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from urllib.request import urlopen
from f_replay import ROOT, INPUTS, FILES, missing_files, checked_day, load, REFERENCE, FEATURES, prediction_view
APP=ROOT/'ddareungi'
REFERENCE_DIR=ROOT/'reference'
LOCK=threading.RLock()
_STATE={'signature':None,'replay':None}


def metrics():
    with (REFERENCE_DIR/'results.csv').open(encoding='utf-8-sig',newline='') as f:
        return [{k:(v if k=='모델' else float(v) if v else None) for k,v in r.items()} for r in csv.DictReader(f)]


def reference_priority():
    with (REFERENCE_DIR/'priority_2025-07-16.csv').open(encoding='utf-8',newline='') as f:
        return [dict(rank=int(r['rank']),station_id=r['station_id'],score=float(r['score']),y=int(r['y'])) for r in csv.DictReader(f)]


def importance():
    with (REFERENCE_DIR/'shap_importance.csv').open(encoding='utf-8',newline='') as f:
        return [dict(feature=r['feature'],label=r['label'],share=float(r['share'])) for r in csv.DictReader(f)]


def signature():
    paths=[INPUTS/name for name in FILES]+[INPUTS/'station_names.csv']
    return tuple((p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in paths if p.is_file())


def get_replay():
    with LOCK:
        if missing_files(): raise FileNotFoundError('공식 파일 미연결: '+', '.join(missing_files()))
        sig=signature()
        if _STATE['signature']!=sig or _STATE['replay'] is None:
            replay=load(progress=lambda stage: print(f"[F 로드] {stage}",flush=True))
            if signature()!=sig:raise ValueError('입력 파일이 로드 중 변경되었습니다. 다시 실행하세요.')
            _STATE.update(signature=sig,replay=replay)
        return _STATE['replay']


def grid(lon,lat,z):
    n=2**z
    return int((lon+180)/360*n),int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n)


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # Avoid stale HTML/JS and cached API data when switching builds.
        if not urlparse(self.path).path.startswith('/imagery/'):
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
        super().end_headers()

    def send_json(self,d,status=200):
        b=json.dumps(d,ensure_ascii=False,allow_nan=False).encode('utf-8')
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        u=urlparse(self.path)
        # A distinct namespace prevents accidental reuse of the old D/E routes.
        if u.path == '/':
            self.send_response(302)
            self.send_header('Location', '/f-replay/')
            self.end_headers()
            return
        if not u.path.startswith('/f-replay/'):
            return self.send_error(404, 'Use /f-replay/')
        self.path = '/' + self.path[len('/f-replay/'):]
        u=urlparse(self.path)
        if u.path=='/api/index':
            return self.send_json({'app_id':'ddareungi-f-replay-v4','missing':missing_files(),
                'reference_commit':REFERENCE,'features':FEATURES,
                'districts':sorted(x[0] for x in json.loads((APP/'seoul-boundary.json').read_text(encoding='utf-8'))['labels'] if x[0].endswith('구'))})
        if u.path=='/api/research':
            return self.send_json({'metrics':metrics(),'priority':reference_priority(),'importance':importance(),'reference_commit':REFERENCE})
        if u.path in ('/api/day','/api/evaluation'):
            value=parse_qs(u.query).get('date',[''])[0]
            try:
                checked_day(value)
                replay=get_replay()
                if u.path=='/api/evaluation':
                    return self.send_json(replay.assessment(value))
                return self.send_json(prediction_view(replay.day(value)))
            except FileNotFoundError as e:return self.send_json({'message':str(e)},409)
            except ImportError:return self.send_json({'message':'예측 라이브러리 설치 필요: python -m pip install -r requirements.txt'},422)
            except (ValueError,KeyError,TypeError) as e:return self.send_json({'message':str(e)},422)
            except Exception as e:
                traceback.print_exc()
                return self.send_json({'message':f'공식 F 처리 실패: {type(e).__name__}: {str(e)[:800]} (터미널 상세 오류 확인)'},500)
        m=re.fullmatch(r'/imagery/(\d{1,2})/(\d{1,6})/(\d{1,6})\.jpg',u.path)
        if m:
            z,y,x=map(int,m.groups())
            if not 8<=z<=18:return self.send_error(404)
            w,n=grid(125.2,38.8,z);e,s=grid(128.8,36.3,z)
            if not(w<=x<=e and n<=y<=s):return self.send_error(404)
            try:
                with urlopen(f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',timeout=5) as r:b=r.read(512001)
                if len(b)>512000 or not b.startswith(b'\xff\xd8'):raise ValueError()
            except Exception:return self.send_error(502,'Imagery unavailable')
            self.send_response(200);self.send_header('Content-Type','image/jpeg');self.send_header('Content-Length',str(len(b)));self.send_header('Cache-Control','public, max-age=3600');self.end_headers();self.wfile.write(b);return
        # Expose only web assets, never input artifacts or directories.
        if u.path not in ('/','/index.html','/style.css','/app.js','/seoul-boundary.json'):return self.send_error(404)
        return super().do_GET()
    def list_directory(self,path):self.send_error(404);return None
