"""Serialize approved pose splits after an explicitly identified running split."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import time

from frozen_docs import verify_frozen_docs

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def wait_for_prior(plan):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handles = [kernel.OpenProcess(0x00100000, False, pid) for pid in plan['wait_for_pids']]
    try:
        deadline = time.monotonic() + 7200
        while any(h and kernel.WaitForSingleObject(h, 0) == 258 for h in handles):
            if time.monotonic() > deadline:
                raise TimeoutError('Prior known split is still running; no second GPU job started')
            time.sleep(3)
    finally:
        for handle in handles:
            if handle:
                kernel.CloseHandle(handle)
    receipt = read(plan['wait_for_receipt'])
    if receipt['status'] != 'completed' or receipt['input_sha256'] != plan['wait_for_input_sha256']:
        raise ValueError('Prior split did not complete successfully')


def main(plan_path):
    plan = read(plan_path)
    freeze = verify_frozen_docs()
    if plan['frozen_snapshot'] != freeze or sha(__file__) != plan['runner_sha256']:
        raise ValueError('Plan rules or runner changed')
    splitter = ROOT / 'tools/split_single_front_native.py'
    if sha(splitter) != plan['splitter_sha256']:
        raise ValueError('Splitter changed')
    out = Path(plan['receipt'])
    if out.exists():
        raise FileExistsError('Batch receipt already exists; inspect it instead of resubmitting')
    state = {'status': 'waiting_for_prior', 'plan': str(plan_path), 'plan_sha256': sha(plan_path), 'jobs': []}
    save(out, state)
    try:
        wait_for_prior(plan)
        for entry in plan['specs']:
            spec_path = Path(entry['path'])
            if sha(spec_path) != entry['sha256'] or verify_frozen_docs() != freeze:
                raise ValueError('Split spec or frozen rules changed')
            spec = read(spec_path)
            if Path(spec['output']).exists():
                raise FileExistsError('Do not repeat an existing native attempt')
            log = spec_path.with_suffix('.run.log')
            row = {'spec': str(spec_path), 'log': str(log), 'status': 'running'}
            state.update(status='running')
            state['jobs'].append(row)
            save(out, state)
            with log.open('x', encoding='utf-8') as stream:
                result = subprocess.run([sys.executable, '-B', str(splitter), '--spec', str(spec_path)],
                                        cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            row['exit_code'] = result.returncode
            if result.returncode:
                raise RuntimeError('Native split failed: ' + str(log))
            receipt_path = Path(spec['output']) / 'execution-receipt.json'
            receipt = read(receipt_path)
            if receipt['status'] != 'completed' or receipt['input_sha256'] != spec['input_sha256']:
                raise ValueError('Native split returned an unexpected receipt')
            row.update(status='completed_visual_review_pending', receipt=str(receipt_path),
                       receipt_sha256=sha(receipt_path))
            save(out, state)
            print(json.dumps(row), flush=True)
        state['status'] = 'completed_visual_review_pending'
        save(out, state)
    except Exception as error:
        state.update(status='failed', error=str(error))
        save(out, state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    main(parser.parse_args().plan.resolve())
