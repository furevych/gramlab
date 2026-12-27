"""Human-GEM (CC BY 4.0) + human WikiPathways (CC0) -> one SQLite database and CSV tables for analytics.
   python build_metabolism_db.py <Human-GEM folder> <wikipathways-database folder> <out folder>"""
import csv,glob,html,json,os,re,sqlite3,sys,zipfile
import yaml
G,W,O=sys.argv[1:4]; os.makedirs(O,exist_ok=True); db=os.path.join(O,'human-metabolism.sqlite')
if os.path.exists(db): os.remove(db)
class L(getattr(yaml,'CSafeLoader',yaml.SafeLoader)): pass
def om(l,n):
    d={}
    for k in n.value:
        for a,b in k.value: d[l.construct_object(a,deep=True)]=l.construct_object(b,deep=True)
    return d
L.add_constructor('tag:yaml.org,2002:omap',om)
raw=yaml.load(open(f'{G}/model/Human-GEM.yml',encoding='utf-8'),Loader=L); M={}
for x in (raw if isinstance(raw,list) else [raw]): M.update(x)
tsv=lambda p:list(csv.DictReader(open(p,encoding='utf-8'),delimiter='\t'))
rx={r['rxns']:r for r in tsv(f'{G}/model/reactions.tsv')}; mx={r['mets']:r for r in tsv(f'{G}/model/metabolites.tsv')}; gx={r['genes']:r for r in tsv(f'{G}/model/genes.tsv')}
c=sqlite3.connect(db); c.executescript('''
create table compartments(compartment text primary key,name text);
create table metabolites(metabolite_id text primary key,molecule_id text,name text,compartment text,formula text,charge real,hmdb text,chebi text,kegg text,pubchem text,smiles text);
create table reactions(reaction_id text primary key,name text,subsystem text,reversible integer,lower_bound real,upper_bound real,equation text,gene_rule text,ec_code text,confidence integer,kegg text,rhea text,refs text);
create table reaction_metabolites(reaction_id text,metabolite_id text,coefficient real,role text);
create table genes(gene_id text primary key,symbol text,name text,uniprot text,entrez text,location text);
create table reaction_genes(reaction_id text,gene_id text);
create table pathways(pathway_id text primary key,name text,description text,url text);
create table pathway_genes(pathway_id text,gene_id text,label text);
create table pathway_metabolites(pathway_id text,hmdb text,chebi text,label text);
create table about(key text,value text);''')
comp=M['compartments']; comp=comp if isinstance(comp,dict) else {k:v for d in comp for k,v in d.items()}
c.executemany('insert into compartments values(?,?)',comp.items())
s=lambda v:'; '.join(map(str,v)) if isinstance(v,list) else ('' if v is None else str(v))
name={}
for m in M['metabolites']:
    x=mx.get(m['id'],{}); name[m['id']]=f"{m['name']} [{m['compartment']}]"
    c.execute('insert into metabolites values(?,?,?,?,?,?,?,?,?,?,?)',(m['id'],x.get('metsNoComp') or m['id'][:-1],m['name'],m['compartment'],m.get('formula',''),m.get('charge'),x.get('metHMDBID',''),x.get('metChEBIID',''),x.get('metKEGGID',''),x.get('metPubChemID',''),x.get('metSmiles','')))
for r in M['reactions']:
    x=rx.get(r['id'],{}); mm=r.get('metabolites') or {}; lo,up=r.get('lower_bound',0),r.get('upper_bound',0)
    side=lambda sign:' + '.join((f'{abs(v):g} ' if abs(v)!=1 else '')+name[k] for k,v in mm.items() if v*sign>0)
    rev=int(lo<0<up); rule=s(r.get('gene_reaction_rule'))
    c.execute('insert into reactions values(?,?,?,?,?,?,?,?,?,?,?,?,?)',(r['id'],s(r.get('name')),s(r.get('subsystem')),rev,lo,up,f"{side(-1)} {'<=>' if rev else '->'} {side(1)}".strip(),rule,s((r.get('annotation') or {}).get('ec-code')),r.get('confidence_score'),x.get('rxnKEGGID',''),x.get('rxnRheaID',''),s(r.get('references'))))
    c.executemany('insert into reaction_metabolites values(?,?,?,?)',[(r['id'],k,v,'consumed' if v<0 else 'produced') for k,v in mm.items()])
    c.executemany('insert into reaction_genes values(?,?)',[(r['id'],g) for g in sorted(set(re.findall(r'ENSG\d+',rule)))])
for g in M['genes']:
    x=gx.get(g['id'],{}); c.execute('insert into genes values(?,?,?,?,?,?)',(g['id'],x.get('geneSymbols',''),x.get('geneNames',''),x.get('geneUniProtID',''),x.get('geneEntrezID',''),x.get('compartments','')))
for p in sorted(glob.glob(f'{W}/pathways/*/*.gpml')):
    t=open(p,encoding='utf-8',errors='replace').read()
    if 'Organism="Homo sapiens"' not in t: continue
    i=os.path.basename(p)[:-5]; n=html.unescape(re.search(r'<Pathway[^>]*? Name="([^"]+)"',t).group(1)); d=re.search(r'WikiPathways-description">(.*?)</Comment>',t,re.S)
    c.execute('insert into pathways values(?,?,?,?)',(i,n,html.unescape(d.group(1)).strip() if d else '',f'https://www.wikipathways.org/pathways/{i}.html'))
    f=p[:-5]+'-datanodes.tsv'
    if os.path.exists(f):
        G1,M1=set(),set()
        for r in tsv(f):
            v=' '.join(str(z) for z in r.values() if z); lab=r.get('Label','')
            e=re.search(r'ENSG\d+',v); h=re.search(r'HMDB\d+',v); b=re.search(r'(?i)chebi:\d+',v)
            if e: G1.add((i,e.group(0),lab))
            if (h or b) and 'etabolite' in v: M1.add((i,h.group(0) if h else '',b.group(0).upper() if b else '',lab))
        c.executemany('insert into pathway_genes values(?,?,?)',sorted(G1)); c.executemany('insert into pathway_metabolites values(?,?,?,?)',sorted(M1))
c.executemany('insert into about values(?,?)',[('Human-GEM version',M['metaData']['version']),('Human-GEM date',str(M['metaData']['date'])),('Human-GEM licence','CC BY 4.0, https://github.com/SysBioChalmers/Human-GEM (credit required)'),('WikiPathways licence','CC0 1.0, https://www.wikipathways.org'),('note','A model of metabolism for research. Not medical advice.')])
c.executescript('''create index i1 on reaction_metabolites(reaction_id);create index i2 on reaction_metabolites(metabolite_id);create index i3 on reaction_genes(reaction_id);create index i4 on reaction_genes(gene_id);create index i5 on metabolites(hmdb);create index i6 on pathway_genes(gene_id);
create view gene_reactions as select g.symbol,g.name gene_name,r.reaction_id,r.name reaction,r.subsystem,r.equation from genes g join reaction_genes rg using(gene_id) join reactions r using(reaction_id);
create view molecule_reactions as select m.name molecule,m.compartment,rm.role,r.reaction_id,r.name reaction,r.subsystem,r.equation from metabolites m join reaction_metabolites rm using(metabolite_id) join reactions r using(reaction_id);'''); c.commit(); c.execute('vacuum')
tabs=['compartments','metabolites','reactions','reaction_metabolites','genes','reaction_genes','pathways','pathway_genes','pathway_metabolites','about']
with zipfile.ZipFile(os.path.join(O,'human-metabolism-csv.zip'),'w',zipfile.ZIP_DEFLATED) as z:
    for t in tabs:
        q=c.execute(f'select * from {t}'); f=os.path.join('/tmp',t+'.csv')
        with open(f,'w',newline='',encoding='utf-8-sig') as h: w=csv.writer(h); w.writerow([a[0] for a in q.description]); w.writerows(q)
        z.write(f,t+'.csv'); os.remove(f); print(f'{t:22s}',c.execute(f'select count(*) from {t}').fetchone()[0])
