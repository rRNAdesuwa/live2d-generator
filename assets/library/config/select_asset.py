"""Project library entry: select existing assets; never generate or modify them."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'tools'))
if __name__ == '__main__':
    runpy.run_path(str(ROOT/'tools/library_assets.py'), run_name='__main__')
