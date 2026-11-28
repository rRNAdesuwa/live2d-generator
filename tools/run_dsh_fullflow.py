"""Stream one fresh, explicitly authorized DSH full-flow session without a short leaf-task timeout."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def run(workspace, evidence, task_file, session_id=None, model='deepseek-flash'):
    workspace, evidence = workspace.resolve(), evidence.resolve()
    home = evidence/'dsh_home'
    if not session_id and ((evidence/'invocation.json').exists() or (home/'sessions').exists()):
        raise FileExistsError('A fresh DSH home and invocation are required')
    if model not in ('deepseek-v4-flash', 'deepseek-flash'):
        raise ValueError('Only the explicitly recorded Flash family is configured')
    suffix = '' if not session_id else '_resume_'+str(len(list(evidence.glob('invocation_resume_*.json')))+1).zfill(3)
    binary = Path(os.environ['LOCALAPPDATA'])/'Programs/DeepSeek Harness/DeepSeek Harness.exe'
    cli = binary.parent/'resources/app.asar/dsh/node_modules/@deepseek-ai/dsh-desktop-host/lib/cli.js'
    if not binary.is_file():
        raise FileNotFoundError(binary)
    settings = evidence/('settings'+suffix+'.yaml')
    settings.write_text('''agent-default-model:
  provider: deepseek-official
  model: deepseek-v4-flash
  reasoningEffort: max
llm-deepseek:
  thinking: enabled
  reasoningEffort: max
  maxTokens: 8192
permission:
  defaultPreset: workspace-write
'''.replace('deepseek-v4-flash', model), encoding='utf-8')
    patch = evidence/('fullflow'+suffix+'.patch.yml')
    def yaml_path(path):
        return "'"+path.as_posix().replace("'", "''")+"'"
    patch.write_text(f'''- id: settings
  config:
    path: {yaml_path(settings)}
    dshHome: {yaml_path(home)}
- id: agent-default-model
  config:
    provider: deepseek-official
    model: deepseek-v4-flash
- id: llm-deepseek
  config:
    thinking: enabled
    reasoningEffort: max
    maxTokens: 8192
'''.replace('deepseek-v4-flash', model), encoding='utf-8')
    task = task_file.read_text(encoding='utf-8-sig').strip()
    argv = [str(binary), '--expose-internals', str(cli), '--profile', 'headless',
            '--patch', str(patch), '--json', *(['--session-id', session_id] if session_id else []), task]
    env = {**os.environ, 'ELECTRON_RUN_AS_NODE': '1', 'DSH_HOME': str(home),
           'DSH_PERMISSION_MODE': 'workspace-write', 'DSH_TOOLS_MODE': 'native',
           'DSH_TELEMETRY_DISABLED': '1', 'PYTHONUTF8': '1'}
    invocation = {'schema': 'dsh-fullflow-invocation/1', 'workspace': str(workspace),
                  'dsh_home': str(home), 'model': 'deepseek-official/'+model,
                  'reasoning_effort': 'max', 'mode': 'workspace-write',
                  'first_task': task, 'argv': argv, 'started_at_unix': time.time(),
                  'session_scope': 'one fresh session for generation, layers and rigging',
                  'status': 'starting', 'arbitrary_process_deadline': None, 'resumed_session_id': session_id}
    write(evidence/('invocation'+suffix+'.json'), invocation)
    with (evidence/('events'+suffix+'.jsonl')).open('wb') as stdout, (evidence/('stderr'+suffix+'.log')).open('wb') as stderr:
        proc = subprocess.Popen(argv, cwd=workspace, env=env, stdout=stdout, stderr=stderr,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        invocation.update(pid=proc.pid, status='running')
        write(evidence/('invocation'+suffix+'.json'), invocation)
        print(json.dumps({'pid': proc.pid, 'status': 'running', 'events': str(evidence/('events'+suffix+'.jsonl'))}), flush=True)
        code = proc.wait()
    invocation.update(status='first_run_ended', returncode=code, ended_at_unix=time.time())
    write(evidence/('invocation'+suffix+'.json'), invocation)
    write(evidence/('first_end.json' if not session_id else 'end'+suffix+'.json'), {**invocation, 'independent_acceptance': 'pending'})
    print(json.dumps({'status': 'first_run_ended', 'returncode': code}), flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--evidence', required=True, type=Path)
    parser.add_argument('--task-file', required=True, type=Path)
    parser.add_argument('--session-id')
    parser.add_argument('--model', default='deepseek-flash')
    args = parser.parse_args()
    raise SystemExit(run(args.workspace, args.evidence, args.task_file, args.session_id, args.model))
