# Portable copy (USB)

Collect tab → **Copy to USB** (or `POST /api/portable {"action":"start","to":"D:\\"}`) writes `gramlab-portable\` to the
drive: `gramlab.exe`, a fallback `.bat`, a Python with only the needed libraries, the program and all data.

- Runs on 64-bit Windows 10/11 with nothing installed. `python311._pth` keeps it away from any Python installed there.
- Skipped: raw downloads (`_dom`), zip backups, logs, the Kaggle token, the optional writer/dense models (torch).
- Collectors and training are off in the copy. Module paths are stored relative to the data folder.
- Refreshing copies only changed files and replaces anything added in the copy.
- `gramlab.exe` is built from `scripts/launcher.c` (`python -m ziglang cc -target x86_64-windows-gnu -Os -s -municode`). It is not signed, so Windows may warn.
- After a power cut: `{"action":"start","to":"D:\\","verify":true}` reads every file on the drive again and replaces damaged ones.
