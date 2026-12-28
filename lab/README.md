# The lab: where new modules are tried before they enter gramlab

Read `GPT_BRIEF.md` first. No real data is needed: `truth.py` makes patients whose causes are known.

```
pip install numpy scipy
python -m lab.check relations            # the engine in gramlab now: the one to beat
python -m lab.check my_module            # your lab/modules/my_module.py
```

| file | what |
|---|---|
| `table.py` | what a module gets and must return |
| `truth.py` | 11 scenes with known truth |
| `check.py` | marks a module |
| `patterns.py` | saved patterns, and which can apply to one case |
| `modules/` | one file per module |
| `inbox/` | proposals that are not reviewed yet; the app never runs them |

A module enters gramlab when it is read line by line, beats or completes the current engine on seeds its author never saw, gives no new false
alarms, and works on the real survey.
