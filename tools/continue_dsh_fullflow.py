"""Keep one headless DSH conversation moving when an external file result arrives.

Never creates a second conversation, authors production decisions, or marks a
stage passed. Re-enters only for an unread real tool result or review decision.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def delivered_results(evidence):
    delivered = set()
    for path in evidence.glob('events*.jsonl'):
        calls = {}
        for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('type') == 'tool_call' and row.get('tool') == 'read':
                calls[row['callId']] = row.get('input', {}).get('file_path')
            elif row.get('type') == 'tool_result' and row.get('status') == 'completed' and row.get('callId') in calls:
                value = calls[row['callId']]
                if value:
                    delivered.add(str(Path(value).resolve()).casefold())
    return delivered


def serve(workspace, evidence, session):
    workspace, evidence = workspace.resolve(), evidence.resolve()
    logs = evidence/'continuations'
    logs.mkdir(exist_ok=True)
    while not (logs/'STOP').exists():
        invocations = list(evidence.glob('invocation*.json'))
        latest = max((read(path) for path in invocations), key=lambda row: row['started_at_unix'])
        if latest.get('status') == 'running':
            time.sleep(3)
            continue
        delivered = delivered_results(evidence)
        candidates = list((workspace/'operations').glob('*.result.json'))
        for project in (workspace/'workspace').iterdir():
            if project.is_dir():
                candidates.extend((project/'operations').glob('*.result.json'))
                candidates.extend((project/'rigging/config/checkpoints').glob('*/decision.json'))
        pending = [path for path in candidates if str(path.resolve()).casefold() not in delivered]
        if not pending:
            time.sleep(3)
            continue
        number = len(list(logs.glob('continuation_*.txt'))) + 1
        task = logs/('continuation_'+str(number).zfill(3)+'.txt')
        task.write_text('同一个会话、同一个总任务的外部执行结果或复核回执已到达。请实际读取下列文件，按结果继续此前待办与完整制作任务；不要另建会话，不要将未通过或仅等待的状态标为完成。\n'
                        +'\n'.join(str(path) for path in pending)+'\n', encoding='utf-8')
        argv = [sys.executable, '-X', 'utf8', '-B', str(Path(__file__).with_name('run_dsh_fullflow.py')),
                '--workspace', str(workspace), '--evidence', str(evidence), '--task-file', str(task),
                '--session-id', session, '--model', 'deepseek-flash']
        with (logs/'supervisor.log').open('a', encoding='utf-8') as stream:
            stream.write(str(time.time())+' starting same-session continuation '+str(number)+'\n')
            stream.flush()
            subprocess.run(argv, stdout=stream, stderr=stream)
        # A repeated unread result does not justify a spin loop without state change.
        after = delivered_results(evidence)
        if any(str(path.resolve()).casefold() not in after for path in pending):
            (logs/'attention.json').write_text(json.dumps({'status': 'needs_attention',
                'reason': 'The same-session continuation did not consume the arriving result',
                'files': [str(path) for path in pending]}, indent=2), encoding='utf-8')
            return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--session-id', required=True)
    args = parser.parse_args()
    serve(args.workspace, args.evidence, args.session_id)
