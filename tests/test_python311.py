"""The laptop runs Python 3.11: every file must compile there. Run: python3.11 tests/test_python311.py"""
import sys
from pathlib import Path

assert sys.version_info[:2] == (3, 11), "run this with Python 3.11"
bad = 0
for f in Path(__file__).resolve().parents[1].rglob("*.py"):
    try:
        compile(f.read_text(encoding="utf-8"), str(f), "exec")
    except SyntaxError as e:
        bad += 1; print("BAD", f, e)
print("ALL OK" if not bad else f"{bad} files do not compile"); sys.exit(bad > 0)
