"""VS Code: 이 파일을 열고 Run Python File (▶)을 누르면 웹 실행."""
from pathlib import Path
import argparse
import os
import sys
import threading
import webbrowser
from functools import partial
from http.server import ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent


def open_browser(url):
    try:
        if webbrowser.open(url, new=2):
            return
        if os.name == 'nt':
            os.startfile(url)
            return
    except Exception:
        pass
    print(f'브라우저 자동 열기 실패. 주소창에 직접 입력: {url}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='따릉이 F 웹 실행')
    parser.add_argument('--port', type=int, default=8878)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        print('Python 3.10 이상을 선택해 주세요.', flush=True)
        return 1
    os.chdir(ROOT)  # VS Code의 작업 폴더와 무관하게 실행
    if not (ROOT / 'ddareungi' / 'index.html').is_file():
        print('웹 파일이 없습니다. 전체 ZIP 압축을 해제해 주세요.', flush=True)
        return 1
    print('출근길 따릉이 부족 위험 예측 — F LightGBM | F 전용 v4', flush=True)
    print(f'실행 폴더: {ROOT}', flush=True)
    from f_replay import missing_files
    if missing_files():
        print('공식 F 파일 미연결: '+', '.join(missing_files()), flush=True)
        print('공식 연구 기록 화면을 먼저 실행합니다. inputs 폴더에 파일을 준비하세요.', flush=True)
    from server import Handler, APP
    handler = partial(Handler, directory=str(APP))
    try:
        httpd = ThreadingHTTPServer(('127.0.0.1', args.port), handler)
    except OSError:
        print(f'포트 {args.port} 사용 중: F 전용 서버에 빈 포트를 배정합니다.', flush=True)
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    with httpd:
        url = f'http://127.0.0.1:{httpd.server_port}/f-replay/'
        print(f'웹 실행 주소: {url}', flush=True)
        print('위 F 전용 주소로만 접속하세요. 이전 D/E 주소(8765)를 사용하지 마세요.', flush=True)
        print('종료: VS Code 터미널에서 Ctrl+C', flush=True)
        if not args.no_browser:
            timer = threading.Timer(0.5, open_browser, args=(url,))
            timer.daemon = True
            timer.start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print('\n웹 서버 종료', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
