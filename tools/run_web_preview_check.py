"""Drive a local preview page in headless Chrome over CDP and collect its result.

Bounded runner: it launches the installed Chrome against an already running local
preview server, polls the page's own result object, records console errors and
exceptions, and closes Chrome again. No desktop input is simulated.
"""
from pathlib import Path
import argparse, json, os, subprocess, sys, tempfile, time, urllib.parse, urllib.request
import websocket

CHROME = Path('C:/Program Files/Google/Chrome/Application/chrome.exe')


def targets(port):
    with urllib.request.urlopen('http://127.0.0.1:%d/json/list' % port, timeout=5) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--debug-port', type=int, default=9223)
    parser.add_argument('--timeout-seconds', type=int, default=300)
    parser.add_argument('--expression', default='JSON.stringify(window.result)')
    parser.add_argument('--compact-result', action='store_true', help='Poll status metadata only; full geometry is already saved by the preview server')
    parser.add_argument('--expected-kind', help='Ignore an earlier base-preview result until the requested audit finishes')
    a = parser.parse_args()
    if a.compact_result:
        if a.expression != 'JSON.stringify(window.result)':
            parser.error('--compact-result cannot be combined with a custom --expression')
        a.expression = "JSON.stringify(window.result && {status:window.result.status,states:window.result.states,kind:window.result.kind,model_sha256:window.result.model_sha256,error:window.result.error,nonfinite:window.result.nonfinite,flipped_triangles:window.result.flipped_triangles})"
    if not CHROME.is_file():
        raise SystemExit('Chrome executable missing')
    a.output.mkdir(parents=True, exist_ok=False)
    shared=os.environ.get("CUBISM_TRIAL_RENDERER_PORT") if a.expected_kind=="generic_sdk_probe" else None
    process=None
    page=None
    socket=None
    if shared:
        parsed=urllib.parse.urlsplit(a.url)
        if parsed.scheme!="http" or parsed.hostname!="127.0.0.1" or not parsed.port or parsed.username or parsed.password:
            raise ValueError("The trial renderer accepts its own loopback SDK probe only.")
        port=int(shared)
        new=urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank",method="PUT")
        with urllib.request.urlopen(new,timeout=8) as response:
            page=json.load(response)
    else:
        profile = Path(tempfile.mkdtemp(prefix='preview_chrome_'))
        with (a.output/"chrome.log").open("wb") as log:
            process = subprocess.Popen(
                [str(CHROME), '--headless=new', '--enable-unsafe-swiftshader', '--no-first-run',
                 '--no-default-browser-check', '--disable-dev-shm-usage', '--remote-allow-origins=*',
                 '--window-size=760,820', '--remote-debugging-port=%d' % a.debug_port,
                 '--user-data-dir=%s' % profile, a.url],
                stdout=subprocess.DEVNULL,stderr=log)
    deadline = time.time() + a.timeout_seconds
    try:
        while page is None and time.time() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Preview Chrome exited with code {process.returncode}; see {a.output/'chrome.log'}")
            try:
                for item in targets(a.debug_port):
                    if item.get('type') == 'page' and item.get('webSocketDebuggerUrl'):
                        page = item
                        break
                if page:
                    break
            except Exception:
                pass
            time.sleep(1)
        if not page:
            raise SystemExit('No page target appeared')
        socket = websocket.create_connection(page['webSocketDebuggerUrl'],timeout=min(a.timeout_seconds, float(os.environ.get('CUBISM_RENDER_COMMAND_TIMEOUT','30'))),suppress_origin=True)
        count = [0]

        def send(method, params=None):
            count[0] += 1
            socket.send(json.dumps({'id': count[0], 'method': method, 'params': params or {}}))
            while True:
                message = json.loads(socket.recv())
                if message.get('id') == count[0]:
                    return message

        send('Runtime.enable')
        send('Log.enable')
        if shared:
            send('Page.navigate',{'url':a.url})
        result, errors = None, []
        while time.time() < deadline:
            evaluation = send('Runtime.evaluate', {'expression': a.expression, 'returnByValue': True,
                                                  'awaitPromise': False})
            value = evaluation.get('result', {}).get('result', {}).get('value')
            if value:
                parsed = json.loads(value) if isinstance(value, str) else value
                completed_kind = not a.expected_kind or parsed.get('kind') == a.expected_kind or parsed.get('status') == 'failed'
                if parsed.get('status') not in (None, 'loading') and completed_kind:
                    result = parsed
                    break
            try:
                socket.settimeout(0.2)
                while True:
                    extra = json.loads(socket.recv())
                    if extra.get('method') in ('Log.entryAdded', 'Runtime.exceptionThrown'):
                        errors.append(extra.get('params'))
            except Exception:
                pass
            socket.settimeout(min(a.timeout_seconds, float(os.environ.get('CUBISM_RENDER_COMMAND_TIMEOUT','30'))))
            time.sleep(2)
        if result is None:
            raise SystemExit('Preview page produced no result within the deadline')
        (a.output / 'browser_result.json').write_text(
            json.dumps({'result': result, 'console_errors': errors,
                        'chrome': str(CHROME), 'url': a.url}, ensure_ascii=False, indent=2),
            encoding='utf-8')
        print(json.dumps({'status': result.get('status'), 'states': result.get('states'),
                          'errors': len(errors)}, ensure_ascii=False))
        if result.get('status') != 'rendered_actual_official_Core_and_Framework':
            print(json.dumps(result, ensure_ascii=False)[:1500])
            return 1
        return 0
    finally:
        if socket is not None:
            socket.close()
        if shared and page:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/close/{page['id']}",timeout=8) as response:
                response.read()
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == '__main__':
    sys.exit(main())
