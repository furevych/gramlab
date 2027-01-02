"""The page: every button the script touches exists, and every address it calls is answered."""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gramlab.system.app import PAGE

js = PAGE[PAGE.index("<script>"):]; html = PAGE[:PAGE.index("<script>")]
have, used = set(re.findall(r'id="(\w+)"', PAGE)), set(re.findall(r"\$\('#(\w+)[' .]", js)) - {"pj_", "rl_d"}
assert not used - have, used - have
server = (Path(__file__).resolve().parent.parent / "gramlab/system/app.py").read_text(encoding="utf-8")
called, known = set(re.findall(r"/api/(\w+)", js)), set(re.findall(r'self\.path == "/api/(\w+)"', server))
assert not called - known, called - known
tabs = re.findall(r'<button[^>]*data-t="(\w+)"', html); assert all(f'<section id="{t}"' in html for t in tabs), tabs
from gramlab.system.words import past
assert past("cause") == "caused" and past("lead") == "led"
print("page ok:", ", ".join(tabs))
