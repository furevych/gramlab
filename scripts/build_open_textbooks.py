import re,json,os,glob,subprocess,html
OUT='/tmp/mods'; os.makedirs(OUT,exist_ok=True)
def write(name,rows,meta):
    d=f'{OUT}/{name}'; os.makedirs(d,exist_ok=True)
    with open(f'{d}/{name}.jsonl','w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps({**r,**{k:meta[k] for k in('license','publisher')},'date':'2026-12-26','type':'reference','tier':2,'language':'en','domain':meta['domain']},ensure_ascii=False)+'\n')
    json.dump({'name':name,'domain':meta['domain'],'tier':2,'weight':1.2,'language':'en','chunk_words':100,'date':'2026-12','enabled':True,'license':meta['license'],'notes':meta['notes']},open(f'{d}/module.json','w'),indent=1)
    print(name,len(rows),'documents',sum(len(r['text'].split()) for r in rows),'words')
def tidy(t):
    t=re.sub(r'\n{3,}','\n\n',t); t=re.sub(r'[ \t]+',' ',t); return t.strip()
# ---- d2l
rows=[]
for p in sorted(glob.glob('/tmp/src/d2l-en/chapter_*/*.md')):
    if any(x in p for x in('chapter_installation','chapter_preface','chapter_notation','references','appendix-tools')): continue
    t=open(p,encoding='utf-8').read()
    t=re.sub(r'```.*?```','',t,flags=re.S); t=re.sub(r'\$\$.*?\$\$','',t,flags=re.S)
    t=re.sub(r'^:(?:label|begin_tab|end_tab|numref|width|eqlabel|bibliography).*$','',t,flags=re.M); t=re.sub(r'^:.*$','',t,flags=re.M)
    t=re.sub(r':(?:numref|eqref|label|ref):`[^`]*`','',t); t=re.sub(r':(?:cite|citet)(?::\w+)?:`[^`]*`','',t)
    t=re.sub(r'!\[[^\]]*\]\([^)]*\)','',t); t=re.sub(r'\[([^\]]*)\]\([^)]*\)',r'\1',t); t=re.sub(r'<[^>]+>','',t)
    t=re.split(r'\n## (?:Exercises|\[?Discussions)',t)[0]
    t=re.sub(r'\$([^$\n]{1,40})\$',lambda m:re.sub(r'\\(?:mathbf|mathrm|mathcal|text|boldsymbol|hat|bar|mathbb)\b|[{}\\]','',m.group(1)),t); t=re.sub(r'\$[^$]*\$','',t); t=re.sub(r'[*_`]{1,3}([^*_`\n]+)[*_`]{1,3}',r'\1',t)
    m=re.search(r'^#\s+(.+)$',t,re.M)
    if not m: continue
    page=re.sub(r'\s*\{.*','',m.group(1)).strip(); rel=p.split('d2l-en/')[1][:-3]
    for i,sec in enumerate(re.split(r'\n#{2,3}\s+',t)):
        lines=sec.strip().split('\n',1); head=re.sub(r'^#\s*','',lines[0]).strip(); body=tidy(lines[1] if len(lines)>1 else '')
        if len(body.split())<40 or head.lower() in('summary','exercises'): 
            if head.lower()!='summary' or len(body.split())<30: continue
        head=head.strip('[]() ').replace('**','')
        title=page if i==0 or head.lower()=='summary' else (head if len(head.split())>1 and not re.match(r'(?i)(?:an?|the|our|putting|relating|fixing|defining|using|getting|summary|some|more|from|behavior|decomposing|training|implementing|reading) ',head) and head.lower() not in('the model','model','training','loss function','reading the dataset','results','overview') else f'{page} — {head}')
        rows.append({'title':title,'text':body,'source':f'https://d2l.ai/{rel}.html'})
write('deep-learning-textbook',rows,{'license':'CC BY-SA 4.0','publisher':'d2l.ai — Dive into Deep Learning (Zhang, Lipton, Li, Smola)','domain':'it','notes':'text of the open textbook Dive into Deep Learning; code, formulas and exercises left out'})
# ---- Open Data Structures
rows=[]
for p in sorted(glob.glob('/tmp/src/ods/latex/*.tex')):
    n=os.path.basename(p)
    if n in('ack.tex','cpp-preface.tex','why.tex','ods.tex'): continue
    t=open(p,encoding='utf-8',errors='replace').read()
    t=re.sub(r'(?<!\\)%.*','',t)
    t=re.sub(r'\\(?:cpp|java|pcode)only\{[^{}]*\}','',t); t=re.sub(r'\\(?:cppimport|javaimport|pcodeimport|codeimport|label|index|cite|figref|chaplabel|seclabel|thmlabel|lemlabel|eqlabel|figlabel|excerlabel|includegraphics)(?:\[[^\]]*\])?\{[^{}]*\}','',t)
    t=re.sub(r'\\begin\{(figure|exc|verbatim|tabular|center|table)\*?\}.*?\\end\{\1\*?\}','',t,flags=re.S)
    t=re.sub(r'#([^#\n]{1,60})#',lambda m:m.group(1),t)
    t=re.sub(r'\\(chap|sec|thm|lem|fig|alg|eq|exc)ref\{[^{}]*\}',lambda m:{'chap':'the chapter','sec':'the section','thm':'the theorem','lem':'the lemma','fig':'the figure'}.get(m.group(1),''),t)
    r=subprocess.run(['pandoc','-f','latex','-t','markdown-raw_tex-tex_math_dollars-raw_attribute','--wrap=none'],input=t,capture_output=True,text=True)
    m=r.stdout
    if not m.strip():                      # one unbalanced brace: convert section by section, keep what converts
        good=[]
        for part in re.split(r'(?=\\(?:sub)*section\{|\\chapter\{)',t):
            q=subprocess.run(['pandoc','-f','latex','-t','markdown-raw_tex-tex_math_dollars-raw_attribute','--wrap=none'],input=part,capture_output=True,text=True)
            if q.stdout.strip(): good.append(q.stdout)
        m='\n\n'.join(good); print(n,'recovered',len(good),'sections')
    m=re.sub(r'\{[#.][^}]*\}','',m); m=re.sub(r'\[\]|\\\n','',m); m=re.sub(r'\\([\[\]*_`<>#$~^|\'"])',r'\1',m); m=re.sub(r'^:::.*$','',m,flags=re.M); m=re.sub(r'\*+([^*\n]+)\*+',r'\1',m); m=re.sub(r'`([^`]+)`',r'\1',m)
    m=re.split(r'\n#+\s+(?:Discussion and Exercises|Exercises)',m)[0]
    chap=None
    for sec in re.split(r'(?m)^#{1,4}\s+',m):
        ls=sec.strip().split('\n',1); 
        if len(ls)<2: 
            chap=chap or (ls[0].strip() if ls[0].strip() and len(ls[0])<90 else None); continue
        h,b=ls[0].strip(),tidy(ls[1])
        if len(h)>100: continue
        chap=chap or h
        if len(b.split())<40: continue
        title=h if ':' in h or len(h.split())>1 and h.lower() not in('summary','the basics') else (chap if h==chap else f'{chap} — {h}')
        b=re.sub(r'\[\^\d+\]:?|~(\w)~',r'\1',b)
        rows.append({'title':re.sub(r'^\w+: (?=An? |The )','',title),'text':b,'source':'https://opendatastructures.org/'})
write('data-structures-textbook',rows,{'license':'CC BY 2.5 CA','publisher':'Open Data Structures (Pat Morin)','domain':'it','notes':'text of the open textbook Open Data Structures; code listings and exercises left out'})
# ---- WikiPathways, human
rows=[];skip=0
for p in sorted(glob.glob('/tmp/src/wikipathways-database/pathways/*/*.gpml')):
    s=open(p,encoding='utf-8',errors='replace').read()
    if 'Organism="Homo sapiens"' not in s: continue
    name=html.unescape(re.search(r'<Pathway[^>]*? Name="([^"]+)"',s).group(1)).strip(); wid=os.path.basename(p)[:-5]
    c=re.search(r'<Comment Source="WikiPathways-description">(.*?)</Comment>',s,re.S)
    d=html.unescape(c.group(1)) if c else ''
    d=re.sub(r'\[([^\]]*)\]\([^)]*\)',r'\1',d); d=re.sub(r'(?im)^.*(?:CPTAC Assay Portal|Proteins on this pathway have targeted assays).*$','',d); d=re.sub(r'https?://\S+','',d); d=re.sub(r'\*\*|__|&nbsp;|<[^>]+>','',d)
    d=tidy(d)
    mets=[]
    for x in re.findall(r'<DataNode TextLabel="([^"]+)"[^>]*Type="Metabolite"',s):
        x=re.sub(r'\s+',' ',html.unescape(x)).strip()
        if x and x not in mets and len(x)<50: mets.append(x)
    if len(d.split())<15: skip+=1; continue
    if len(mets)>=3: d+=f'\nMetabolites shown in the {name} pathway: '+', '.join(mets[:30])+'.'
    rows.append({'title':name if 'pathway' in name.lower() or len(name.split())>1 else f'{name} pathway','text':d,'source':f'https://www.wikipathways.org/pathways/{wid}.html'})
print('skipped without description',skip)
write('human-pathways',rows,{'license':'CC0 1.0','publisher':'WikiPathways','domain':'med','notes':'descriptions and metabolite lists of the human pathways in WikiPathways'})
