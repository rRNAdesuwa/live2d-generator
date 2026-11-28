"""Reusable sampling monitor for long local inferences (TOOL §5.1).

Samples the inference queue, GPU, process liveness, watched directories and log
growth every N seconds and appends one JSON line per sample. It never submits,
retries or kills work; it only observes.
"""
import argparse, json, os, subprocess, sys, time, urllib.request
from pathlib import Path


def get_json(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.load(r)
    except Exception as exc:
        return {'error': type(exc).__name__ + ': ' + str(exc)}


def gpu():
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
        return [{'util_pct': float(line.split(',')[0]), 'mem_used_mib': float(line.split(',')[1]),
                 'mem_total_mib': float(line.split(',')[2]), 'temp_c': float(line.split(',')[3])} for line in out]
    except Exception as exc:
        return {'error': type(exc).__name__ + ': ' + str(exc)}


def processes():
    """Project inference processes with RSS and CPU seconds, read through psutil."""
    try:
        import psutil
    except Exception as exc:
        return [{'error': 'psutil unavailable: '+str(exc)}]
    import re
    pattern = re.compile(r'ComfyUI_qwen21|run_seethrough|inference_psd|psd_workflow|see_through|03_split')
    rows = []
    for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'memory_info']):
        try:
            cmd = ' '.join(proc.info['cmdline'] or [])
            if not pattern.search(cmd):
                continue
            row = {'pid': proc.info['pid'], 'name': proc.info['name'],
                   'rss_mb': round(proc.info['memory_info'].rss/1048576, 1)}
            try:
                row['cpu_s'] = round(sum(proc.cpu_times()[:2]), 1)
            except Exception:
                row['cpu_s'] = None
            row['cmd'] = cmd[:260]
            rows.append(row)
        except Exception:
            continue
    return rows


def tree(path):
    root = Path(path)
    if not root.exists():
        return {'path': str(root), 'exists': False}
    files = [p for p in root.rglob('*') if p.is_file()]
    newest = max(files, key=lambda p: p.stat().st_mtime, default=None)
    return {'path': str(root), 'exists': True, 'files': len(files),
            'bytes': sum(p.stat().st_size for p in files),
            'newest': None if newest is None else {
                'file': str(newest.relative_to(root)), 'bytes': newest.stat().st_size,
                'mtime': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(newest.stat().st_mtime))}}


def log_state(path):
    root = Path(path)
    if not root.exists():
        return {'path': str(root), 'exists': False}
    files = [root] if root.is_file() else sorted([p for p in root.rglob('*') if p.is_file()], key=lambda p: p.stat().st_mtime)
    last = files[-1] if files else None
    if last is None:
        return {'path': str(root), 'exists': True, 'files': 0}
    tail = ''
    try:
        with last.open('r', encoding='utf-8', errors='replace') as fh:
            fh.seek(max(0, last.stat().st_size - 4096))
            tail = [line for line in fh.read().splitlines() if line.strip()][-1:][0][:240] if fh.read() is not None else ''
    except Exception:
        tail = ''
    return {'path': str(root), 'exists': True, 'files': len(files), 'newest': str(last),
            'bytes': last.stat().st_size,
            'mtime': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(last.stat().st_mtime)),
            'tail': tail}


def compact(sample):
    queue = sample['comfy']['queue']
    if isinstance(queue, dict) and 'error' not in queue:
        q = 'q=%d/%d' % (len(queue.get('queue_running') or []), len(queue.get('queue_pending') or []))
    else:
        q = 'q=?'
    g = sample['gpu']
    if isinstance(g, list) and g:
        gs = 'gpu=%d%%/%dMiB' % (round(g[0]['util_pct']), round(g[0]['mem_used_mib']))
    else:
        gs = 'gpu=?'
    procs = ','.join('pid%s:rss%.0f' % (p.get('pid'), p.get('rss_mb') or 0) for p in sample['processes'] if 'pid' in p)
    watches = ';'.join('%s:%d/%dB' % (Path(w['path']).name, w.get('files', 0), w.get('bytes', 0)) for w in sample['watch'])
    return '%s %s %s procs=[%s] watch=[%s]' % (sample['utc'], q, gs, procs, watches)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--interval', type=float, default=20)
    ap.add_argument('--count', type=int, default=180)
    ap.add_argument('--comfy-url', default='http://127.0.0.1:47844')
    ap.add_argument('--watch', action='append', default=[])
    ap.add_argument('--log', action='append', default=[])
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('a', encoding='utf-8') as out:
        for i in range(a.count):
            sample = {
                'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'label': a.label,
                'comfy': {'queue': get_json(a.comfy_url + '/queue'),
                          'stats': get_json(a.comfy_url + '/system_stats')},
                'gpu': gpu(),
                'processes': processes(),
                'watch': [tree(w) for w in a.watch],
                'log': [log_state(l) for l in a.log],
            }
            out.write(json.dumps(sample, ensure_ascii=False) + '\n')
            out.flush()
            print(compact(sample), flush=True)
            if sample['comfy']['queue'] == {'error': 'URLError: <urlopen error [WinError 10061] 由于目标计算机积极拒绝，无法连接。>'} and not a.watch:
                pass
            if i + 1 < a.count:
                time.sleep(a.interval)


if __name__ == '__main__':
    main()
