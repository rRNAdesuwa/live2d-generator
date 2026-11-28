"""Run the project's retained DeepSeek visual review with the DSH credential ref.

The API key is read from the user's DSH credentials file (refs.DEEPSEEK_API_KEY)
and only injected into this process environment. It is never printed, logged or
written next to evidence. Everything else is deepseek_visual_review.call().
"""
import argparse, json, os, sys
from pathlib import Path

HOME = Path(os.environ.get('USERPROFILE', str(Path.home())))
CRED = HOME / '.dsh' / '.credentials.yaml'


def load_key():
    if os.environ.get('DEEPSEEK_API_KEY'):
        return os.environ['DEEPSEEK_API_KEY']
    text = CRED.read_text(encoding='utf-8')
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('DEEPSEEK_API_KEY:'):
            return stripped.split(':', 1)[1].strip().strip('"\'')
    raise SystemExit('DEEPSEEK_API_KEY ref not found in DSH credentials')


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from deepseek_visual_review import call
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    os.environ['DEEPSEEK_API_KEY'] = load_key()
    call(a.spec, a.output)


if __name__ == '__main__':
    main()
