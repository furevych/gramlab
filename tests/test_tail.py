"""The history file is followed, not read again at every look."""
import sys,json,tempfile,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent))
from gramlab.system.gym import Tail
p=pathlib.Path(tempfile.mkdtemp())/'a.jsonl'; t=Tail(p,lambda r:r if r['a']%2 else None); assert t.look().n==0
p.write_text('{"a":1}\n{"a":2}\n{"a":3'); assert t.look().n==2 and len(t.rows)==1
open(p,'a').write('}\n'); assert t.look().n==3 and len(t.rows)==2; p.write_text('{"a":5}\n'); assert t.look().n==1 and t.rows==[{'a':5}]; print('tail ok')
