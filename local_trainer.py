#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
積木神經網路:本機訓練小幫手

讓網站用你自己電腦的顯示卡(或 CPU)訓練畫布上的架構。訓練進度會即時顯示在網站上,
訓練完的紀錄直接傳回網站,不用下載、上傳檔案。

需要:Python 3.8 以上,以及 PyTorch 和 torchvision(安裝方式見 https://pytorch.org)。
不需要其他套件。

用法:
    python local_trainer.py              啟動,並自動打開網站
    python local_trainer.py --help       看所有選項

安全性:
- 只在自己的電腦上開服務(127.0.0.1),網路上的其他電腦連不到。
- 網頁第一次連線要輸入終端機上顯示的配對碼,所以只有你自己打開的網頁能叫它訓練。
- 只接受「下載這個檔的那個網站」和小幫手自己提供的網頁連線;要加其他網址用 --allow-origin。
- 配對成功後,通行證只給配對的那個網站用;其他網站拿到也不能用。
- 它會執行網站送來的 PyTorch 訓練程式。不用時,在這個視窗按 Ctrl+C 關掉。
"""
import argparse
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

VERSION = 1
DEFAULT_PORT = 5190
# 從網站下載這個檔時,網站會把自己的網址填進來,啟動時就能自動打開網站
SITE_URL = ''
HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_ANY = re.compile(r'^http://(localhost|127\.0\.0\.1)(:\d+)?$')  # 沒填網站網址時才用:只接受本機網頁
MAX_UPLOAD = 4 * 1024 ** 3  # 自己的資料 zip 最大 4 GB
MAX_TRIES = 5               # 配對碼輸錯這麼多次就換一組
SERVE_EXT = {'.html', '.js', '.mjs', '.css', '.json', '.svg', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.ico',
             '.woff', '.woff2', '.wasm', '.py', '.md', '.txt'}  # 小幫手提供網站檔案時,只給這些種類


def origin_of(url):
    """https://name.github.io/repo/ → https://name.github.io"""
    u = urlparse(url or '')
    return f'{u.scheme}://{u.netloc}'.lower() if u.scheme in ('http', 'https') and u.netloc else ''

if hasattr(sys.stdout, 'reconfigure'):  # Windows 的命令提示字元也能顯示中文
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')


def say(msg=''):
    print(msg, flush=True)


def is_wsl():
    try:
        return bool(os.environ.get('WSL_DISTRO_NAME')) or 'microsoft' in platform.uname().release.lower()
    except Exception:
        return False


def open_browser(url):
    # 在 WSL 裡,Python 的 webbrowser 會用 Linux 這邊設定的程式開網址(可能是某個桌面 App,不一定是瀏覽器),
    # 所以改用 Windows 的預設瀏覽器
    if is_wsl():
        quoted = url.replace("'", "''")
        for cmd in (['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', f"Start-Process '{quoted}'"],
                    ['cmd.exe', '/c', 'start', '', url.replace('&', '^&')]):
            if shutil.which(cmd[0]):
                try:
                    subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     cwd='/mnt/c' if os.path.isdir('/mnt/c') else None)
                    return
                except OSError:
                    continue
        say(f'沒辦法自動打開瀏覽器,請自己用瀏覽器打開:{url}')
        return
    try:
        if not webbrowser.open(url):
            say(f'沒辦法自動打開瀏覽器,請自己用瀏覽器打開:{url}')
    except Exception:
        say(f'沒辦法自動打開瀏覽器,請自己用瀏覽器打開:{url}')


# ---------- 檢查 PyTorch 和硬體 ----------
def check_torch():
    try:
        import torch
        import torchvision
    except ImportError as e:
        say('✗ 找不到 PyTorch 或 torchvision:' + str(e))
        say('')
        say('請先安裝 PyTorch:打開 https://pytorch.org ,在首頁的 "Install PyTorch" 選好你的作業系統和')
        say('顯示卡(沒有 NVIDIA 顯示卡就選 CPU),複製它給的那一行指令執行。例如:')
        say('    pip install torch torchvision')
        say('裝好之後再執行一次 python local_trainer.py。')
        sys.exit(1)
    info = {'torch': torch.__version__, 'torchvision': torchvision.__version__, 'python': sys.version.split()[0]}
    if torch.cuda.is_available():
        info.update(device='cuda', deviceName=torch.cuda.get_device_name(0))
        try:
            info['memoryGB'] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
        except Exception:
            pass
    elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        info.update(device='mps', deviceName='Apple 晶片 GPU')
    else:
        info.update(device='cpu', deviceName='CPU')
        if shutil.which('nvidia-smi'):
            info['warning'] = ('你的電腦有 NVIDIA 顯示卡,但目前的 PyTorch 用不到它(可能裝成 CPU 版,或版本太舊不支援這張顯示卡)。'
                               '到 https://pytorch.org 選 CUDA 版本重新安裝,訓練會快很多。')
    return info


# ---------- 訓練工作 ----------
class Trainer:
    def __init__(self, data_dir):
        self.lock = threading.Lock()
        self.data_dir = data_dir
        self.work_dir = tempfile.mkdtemp(prefix='dl-arch-toy-')
        self.code = self.new_code()
        self.tries = 0
        self.tokens = {}  # 通行證 → 配對的網站
        self.uploads = {}
        self.job = None
        self.stop = threading.Event()

    @staticmethod
    def new_code():
        return '%06d' % secrets.randbelow(10 ** 6)

    def pair(self, code, origin):
        with self.lock:
            if secrets.compare_digest(str(code).strip(), self.code):
                token = secrets.token_urlsafe(24)
                self.tokens[token] = origin
                self.tries = 0
                say(f'✓ 網頁已配對成功({origin})。')
                return token
            self.tries += 1
            if self.tries >= MAX_TRIES:
                self.code, self.tries = self.new_code(), 0
                say(f'! 配對碼輸錯太多次,已換一組新的配對碼:{self.code}')
            return None

    def authorized(self, token, origin):
        return bool(token) and any(secrets.compare_digest(token, t) and o == origin for t, o in self.tokens.items())

    def busy(self):
        return self.job is not None and self.job['state'] == 'running'

    def status(self):
        with self.lock:
            j = self.job
            if not j:
                return {'state': 'idle'}
            out = {k: v for k, v in j.items() if k not in ('result', 'log')}
            out['log'] = j['log'][-40:]
            return out

    def start(self, script, upload_id, origin):
        with self.lock:
            if self.busy():
                return None, '已經有一個訓練在跑了。'
            zip_path = ''
            if upload_id:
                zip_path = self.uploads.get(upload_id, '')
                if not zip_path:
                    return None, '找不到上傳的資料檔,請重新選擇 zip 檔。'
            jid = secrets.token_hex(4)
            self.stop.clear()
            self.job = {'id': jid, 'state': 'running', 'phase': '準備資料', 'started': time.time(), 'epoch': 0, 'epochs': None,
                        'batch': 0, 'batches': None, 'loss': None, 'hist': [], 'log': [], 'error': None, 'result': None,
                        'resultSize': 0}
        say('')
        say(f'▶ 收到訓練工作(來自 {origin or "本機"})')
        threading.Thread(target=self.run, args=(script, zip_path), daemon=True).start()
        return jid, None

    def run(self, script, zip_path):
        j = self.job

        def jprint(*args, sep=' ', end='\n', **_):
            s = sep.join(str(a) for a in args)
            say('  │ ' + s)
            with self.lock:
                j['log'].append(s)
                del j['log'][:-200]

        def report(kind, **kw):
            with self.lock:
                if kind == 'start':
                    j.update(phase='訓練中', epochs=kw.get('epochs'), batches=kw.get('batches'), params=kw.get('params'),
                             device=kw.get('device'), half=kw.get('half'))
                    j['hist'].append({'epoch': 0, 'valLoss': kw.get('valLoss'), 'valAcc': kw.get('valAcc')})
                elif kind == 'batch':
                    j.update(epoch=kw['epoch'] - 1, batch=kw['batch'], batches=kw['batches'], loss=kw['loss'])
                elif kind == 'epoch':
                    j.update(epoch=kw['epoch'], batch=0)
                    j['hist'].append({k: kw.get(k) for k in ('epoch', 'loss', 'acc', 'valLoss', 'valAcc', 'seconds')})

        g = {'__name__': '__dl_arch_toy_job__', 'print': jprint, 'report': report, 'should_stop': self.stop.is_set,
             'DATA_DIR': self.data_dir, 'WORK_DIR': self.work_dir, 'DATA_ZIP': zip_path}
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            exec(compile(script, '<網站送來的訓練程式>', 'exec'), g)
            rec = g.get('RESULT')
            if not isinstance(rec, dict):
                raise RuntimeError('訓練程式沒有產生訓練紀錄。')
            with self.lock:
                j['phase'] = '打包結果'
            data = json.dumps(rec, ensure_ascii=False).encode('utf-8')
            with self.lock:
                j.update(result=data, resultSize=len(data), state='stopped' if self.stop.is_set() else 'done', phase='完成')
            say(f'✓ 訓練{"已停止" if self.stop.is_set() else "完成"},紀錄 {len(data) / 1e6:.1f} MB,等網頁取回。')
        except BaseException as e:  # 包含 SystemExit;小幫手本身不能因為訓練程式出錯而結束
            tb = traceback.format_exc()
            msg = f'{type(e).__name__}: {e}'
            for line in tb.strip().splitlines()[-8:]:
                say('  ✗ ' + line)
            hint = ''
            if 'out of memory' in str(e).lower():
                hint = '顯示卡記憶體不夠:把 batch size 調小,或把模型改小一點。'
            elif 'urlopen' in tb or 'URLError' in tb or 'HTTP Error' in tb:
                hint = '下載資料集失敗:請確認電腦有連上網路,或稍後再試。'
            with self.lock:
                j.update(state='error', error=msg, hint=hint, trace=tb[-3000:], phase='出錯')
        finally:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def save_upload(self, rfile, length, name):
        uid = secrets.token_hex(6)
        path = os.path.join(self.work_dir, f'upload-{uid}.zip')
        left = length
        with open(path, 'wb') as f:
            while left > 0:
                chunk = rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left:
            os.remove(path)
            raise ValueError('上傳中斷了,請再試一次。')
        with self.lock:
            for old in self.uploads.values():  # 只留最新的一份
                try:
                    os.remove(old)
                except OSError:
                    pass
            self.uploads = {uid: path}
        say(f'✓ 收到資料檔 {name}({length / 1e6:.1f} MB)')
        return uid


# ---------- HTTP 服務 ----------
def make_handler(trainer, info, port, serve_dir, allowed, local_any):
    hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}

    class Handler(SimpleHTTPRequestHandler):
        server_version = 'dl-arch-toy-trainer/%d' % VERSION
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                          '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json',
                          '.css': 'text/css', '.svg': 'image/svg+xml', '.wasm': 'application/wasm', '.py': 'text/plain; charset=utf-8'}

        def __init__(self, *a, **kw):
            super().__init__(*a, directory=serve_dir or HERE, **kw)

        def log_message(self, fmt, *args):  # 不要每個請求都印一行
            pass

        # 擋掉 DNS rebinding:網址列一定要是 127.0.0.1 或 localhost
        def host_ok(self):
            return self.headers.get('Host', '') in hosts

        def origin(self):
            return self.headers.get('Origin')

        def allowed_origin(self, o):
            return o.lower() in allowed or (local_any and bool(LOCAL_ANY.match(o)))

        def origin_ok(self):
            o = self.origin()
            return o is None or self.allowed_origin(o)

        # 通行證綁定的網站:同一個網站的 GET 不一定帶 Origin,這時就是小幫手自己的網頁
        def who(self):
            return (self.origin() or f"http://{self.headers.get('Host', '')}").lower()

        def cors(self):
            o = self.origin()
            if o and self.allowed_origin(o):
                self.send_header('Access-Control-Allow-Origin', o)
                self.send_header('Vary', 'Origin')
                self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Token, X-File-Name')
                self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
                self.send_header('Access-Control-Allow-Private-Network', 'true')
                self.send_header('Access-Control-Max-Age', '600')

        def reply(self, code, obj=None, raw=None):
            body = raw if raw is not None else json.dumps(obj if obj is not None else {}, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.cors()
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def guard(self, need_token=True):
            if not self.host_ok():
                self.reply(403, {'error': '只接受 127.0.0.1 或 localhost 的連線。'})
                return False
            if not self.origin_ok():
                self.reply(403, {'error': f'不接受來自 {self.origin()} 的網頁。需要的話,啟動時加上 --allow-origin {self.origin()}'})
                return False
            if need_token and not trainer.authorized(self.headers.get('X-Token', ''), self.who()):
                self.reply(401, {'error': '還沒配對,或配對已失效(小幫手重新啟動過)。請輸入終端機上的配對碼。'})
                return False
            return True

        def body_json(self):
            n = int(self.headers.get('Content-Length') or 0)
            if n > 20 * 1024 ** 2:
                raise ValueError('內容太大。')
            return json.loads(self.rfile.read(n) or b'{}')

        def do_OPTIONS(self):
            if not self.host_ok() or not self.origin_ok():
                self.send_response(403)
                self.end_headers()
                return
            self.send_response(204)
            self.cors()
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path
            if path.startswith('/api/'):
                if path == '/api/hello':
                    if self.guard(need_token=False):
                        self.reply(200, {'app': 'dl-arch-toy-trainer', 'version': VERSION, **info,
                                         'paired': trainer.authorized(self.headers.get('X-Token', ''), self.who()), 'busy': trainer.busy()})
                    return
                if not self.guard():
                    return
                if path == '/api/status':
                    return self.reply(200, trainer.status())
                if path == '/api/result':
                    j = trainer.job
                    if not j or not j.get('result'):
                        return self.reply(404, {'error': '還沒有訓練結果。'})
                    return self.reply(200, raw=j['result'])
                return self.reply(404, {'error': '沒有這個功能。'})
            # 網站本身(小幫手放在專案資料夾裡時)
            if not serve_dir or not self.host_ok():
                self.send_error(404)
                return
            root = os.path.realpath(serve_dir)
            real = os.path.realpath(self.translate_path(self.path))
            if os.path.isdir(real):
                real = os.path.join(real, 'index.html')
            rel = os.path.relpath(real, root)
            # 只給專案資料夾裡、不是隱藏檔、而且是網站會用到的檔案種類(連結到外面的檔案也擋掉)
            if (rel == '..' or rel.startswith('..' + os.sep) or os.path.isabs(rel)
                    or any(seg.startswith('.') for seg in rel.split(os.sep))
                    or os.path.splitext(real)[1].lower() not in SERVE_EXT or not os.path.isfile(real)):
                self.send_error(404)
                return
            super().do_GET()

        def do_HEAD(self):
            self.send_error(405)

        def list_directory(self, path):  # 不列出資料夾內容
            self.send_error(404)
            return None

        def do_POST(self):
            path = urlparse(self.path).path
            if path == '/api/pair':
                if not self.guard(need_token=False):
                    return
                try:
                    code = self.body_json().get('code', '')
                except Exception:
                    return self.reply(400, {'error': '格式不對。'})
                token = trainer.pair(code, self.who())
                return self.reply(200, {'token': token}) if token else self.reply(403, {'error': '配對碼不對,請看小幫手視窗上顯示的 6 位數字。'})
            if not self.guard():
                return
            try:
                if path == '/api/upload':
                    n = int(self.headers.get('Content-Length') or 0)
                    if n <= 0 or n > MAX_UPLOAD:
                        return self.reply(413, {'error': '檔案是空的,或超過 4 GB。'})
                    name = unquote(self.headers.get('X-File-Name', 'data.zip'))
                    return self.reply(200, {'id': trainer.save_upload(self.rfile, n, name)})
                if path == '/api/train':
                    b = self.body_json()
                    if not isinstance(b.get('script'), str):
                        return self.reply(400, {'error': '缺少訓練程式。'})
                    jid, err = trainer.start(b['script'], b.get('upload'), self.origin())
                    return self.reply(409 if err else 200, {'error': err} if err else {'job': jid})
                if path == '/api/stop':
                    if trainer.busy():
                        trainer.stop.set()
                        say('■ 網頁要求停止:這個 batch 結束後停止。')
                    return self.reply(200, {'ok': True})
                return self.reply(404, {'error': '沒有這個功能。'})
            except Exception as e:
                traceback.print_exc()
                return self.reply(500, {'error': f'{type(e).__name__}: {e}'})

    return Handler


def main():
    ap = argparse.ArgumentParser(description='積木神經網路:本機訓練小幫手')
    ap.add_argument('--port', type=int, default=DEFAULT_PORT, help=f'服務的連接埠(預設 {DEFAULT_PORT})')
    ap.add_argument('--data-dir', default=os.path.join(os.path.expanduser('~'), '.cache', 'dl-arch-toy', 'data'),
                    help='內建資料集(MNIST 等)下載到哪裡')
    ap.add_argument('--site', default=SITE_URL, help='啟動後要打開的網站網址')
    ap.add_argument('--no-browser', action='store_true', help='不要自動打開瀏覽器')
    ap.add_argument('--no-serve', action='store_true', help='不要同時提供網站檔案(預設:和 index.html 放在一起時會提供)')
    ap.add_argument('--allow-origin', action='append', default=[], help='額外允許連線的網站,例如 https://example.com')
    args = ap.parse_args()

    say('積木神經網路:本機訓練小幫手')
    say('檢查 PyTorch…')
    info = check_torch()
    say(f'✓ PyTorch {info["torch"]}(Python {info["python"]})')
    say(f'✓ 訓練會使用:{info["deviceName"]}' + (f'({info["memoryGB"]} GB)' if info.get('memoryGB') else ''))
    if info.get('warning'):
        say('! ' + info['warning'])
    if info['device'] == 'cpu':
        say('  (只有 CPU 也能訓練,小模型沒問題;大模型會很慢,可以改用網站上的 Colab 筆記本。)')

    serve_dir = None if args.no_serve else (HERE if os.path.isfile(os.path.join(HERE, 'index.html')) else None)
    trainer = Trainer(os.path.abspath(os.path.expanduser(args.data_dir)))
    allowed = {origin_of(o) for o in args.allow_origin} - {''}
    site = origin_of(args.site)
    if site:
        allowed.add(site)
    if serve_dir:
        allowed |= {f'http://localhost:{args.port}', f'http://127.0.0.1:{args.port}'}
    local_any = not allowed  # 什麼網址都沒設定時(例如直接從專案拿這個檔),才放寬成所有本機網頁
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(trainer, info, args.port, serve_dir, allowed, local_any))
    except OSError:
        say(f'✗ 連接埠 {args.port} 已經被占用。可能已經開了一個小幫手;或用 --port 換一個,例如 --port {args.port + 1}')
        sys.exit(1)
    server.daemon_threads = True

    frag = f'pair={trainer.code}' + (f'&port={args.port}' if args.port != DEFAULT_PORT else '')
    url = f'http://localhost:{args.port}/#{frag}' if serve_dir else (f'{args.site.split("#")[0]}#{frag}' if args.site else '')
    say('')
    say('=' * 56)
    say(f'  已啟動。配對碼:{trainer.code}')
    say('=' * 56)
    if url:
        say(f'網站:{url.split("#")[0]}(自動打開的網頁會自己配對)')
    else:
        say('打開積木神經網路網站 → ③ 訓練 →「用自己的電腦訓練」→ 連線,輸入上面的配對碼。')
    say('接受連線的網站:' + ('、'.join(sorted(allowed)) if allowed else '只有本機網頁(localhost)') + '(要加別的用 --allow-origin)')
    say(f'內建資料集存放在:{trainer.data_dir}')
    say('不用時,在這個視窗按 Ctrl+C 關掉。')
    say('')
    if url and not args.no_browser:
        threading.Timer(0.8, lambda: open_browser(url)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        say('\n已關閉。')
    finally:
        trainer.stop.set()
        server.server_close()
        shutil.rmtree(trainer.work_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
