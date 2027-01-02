"""Which version of the program this is."""
import os, subprocess


def rev():
    fixed = os.path.join(os.path.dirname(__file__), "..", "..", "VERSION")          # a portable copy has no git
    if os.path.exists(fixed):
        with open(fixed, encoding="utf-8") as f:
            return f.read().strip()
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)).stdout.strip()
    except Exception:
        return ""
