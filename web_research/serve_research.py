"""Serve the already computed research replay locally; standard library only."""
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from threading import Timer
import webbrowser

if __name__=='__main__':
    app=Path(__file__).resolve().parent/'ddareungi'
    if not (app/'research.json').is_file() or not (app/'research.html').is_file():
        raise SystemExit('Missing research replay files')
    with ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(app))) as server:
        url=f'http://127.0.0.1:{server.server_port}/research.html'
        print(url,flush=True)
        Timer(.5,lambda:webbrowser.open(url)).start()
        try:server.serve_forever()
        except KeyboardInterrupt:pass
