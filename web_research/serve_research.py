from pathlib import Path
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from threading import Timer
import webbrowser,argparse
ROOT=Path(__file__).resolve().parent
class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control','no-store');super().end_headers()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--no-browser',action='store_true');p.add_argument('--port',type=int,default=0);a=p.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',a.port),partial(Handler,directory=str(ROOT/'ddareungi'))) as server:
        url=f'http://127.0.0.1:{server.server_port}/';print(url,flush=True)
        if not a.no_browser:Timer(.4,lambda:webbrowser.open(url)).start()
        try:server.serve_forever()
        except KeyboardInterrupt:pass
