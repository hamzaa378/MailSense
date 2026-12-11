"""Pinned public English benchmark acquisition. Untrusted email text is inert; no link/attachment access."""
import argparse,csv,datetime as dt,hashlib,json,mailbox,re,os
from pathlib import Path
from collections import Counter
from email import policy
from email.parser import BytesParser
from acquire_v09 import digest
from research_v10 import atomic_json,template
from text_processing import html_text
ZEN='https://zenodo.org/records/23954793/files/'
NAZ='https://monkey.org/~jose/phishing/'
FILES={
 'Phishing_validation_emails_v3.csv':(ZEN+'Phishing_validation_emails_v3.csv?download=1','7047687b5a0040907f40b8728cfd3d68',1_000_000),
 'phishing_v3_metadata.csv':(ZEN+'phishing_v3_metadata.csv?download=1','3b79f7817d7f9f631032689c506b3414',1_000_000),
 'phishing-2025':(NAZ+'phishing-2025',None,35_000_000),
}

def md5(path):
    h=hashlib.md5(usedforsecurity=False)
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()

def acquire(root,skip_nazario=False):
    import requests
    root=Path(root);root.mkdir(parents=True,exist_ok=True);manifest=root/'PROVENANCE.json'
    old=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {};res={}
    for name,(url,expected,limit) in FILES.items():
        if name=='phishing-2025' and skip_nazario:continue
        p=root/name;tmp=root/(name+'.partial')
        if p.exists() and ((expected and md5(p)==expected) or (not expected and name in old and digest(p)==old[name]['sha256'])):
            pass
        else:
            with requests.get(url,stream=True,timeout=(30,120)) as r:
                r.raise_for_status();n=0
                with tmp.open('wb') as f:
                    for b in r.iter_content(65536):
                        n+=len(b)
                        if n>limit:raise ValueError('Download exceeds size bound')
                        f.write(b)
            if expected and md5(tmp)!=expected:raise ValueError('Publisher checksum mismatch: '+name)
            if name=='phishing-2025':
                with tmp.open('rb') as f:
                    if not f.read(5)==b'From ':raise ValueError('Expected mbox archive')
            os.replace(tmp,p)
        res[name]={'url':url,'sha256':digest(p),'publisher_md5':expected,'license':'CC-BY-4.0'}
        # Persist each completed acquisition, so an interrupted download can resume at the file boundary.
        old.update(res);atomic_json(manifest,old);print('ACQUIRED',name,flush=True)
    return res

def verified_file(root,name):
    p=Path(root)/name;m=json.loads((Path(root)/'PROVENANCE.json').read_text(encoding='utf-8'));v=m[name];url,expected,_=FILES[name]
    if v['url']!=url or digest(p)!=v['sha256'] or (expected and md5(p)!=expected):raise ValueError('Source integrity mismatch: '+name)
    return p

def read_zenodo(root,expected_count=2000):
    p=verified_file(root,'Phishing_validation_emails_v3.csv');m=verified_file(root,'phishing_v3_metadata.csv')
    return parse_zenodo(p,m,expected_count)

def parse_zenodo(csvpath,metapath,expected_count=2000):
    with open(csvpath,encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    with open(metapath,encoding='utf-8-sig',newline='') as f:meta=list(csv.DictReader(f))
    if len(rows)!=expected_count or len(meta)!=len(rows):raise ValueError('Unexpected benchmark counts')
    out=[]
    for i,(r,m) in enumerate(zip(rows,meta),1):
        label=r['Email Type'];text=r['Email Text'].strip();origin=m['source_category'];family=m['template_id']
        if label not in ('Safe Email','Phishing Email') or m['email_type']!=label or int(m['record_id'])!=i or origin not in ('original_v1','generated_v3') or not family or len(text)<10:raise ValueError('Benchmark annotation mismatch')
        if (origin=='original_v1')!=(family=='ORIGINAL'):raise ValueError('Inconsistent benchmark origin')
        out.append({'text':text[:10000],'subject':'','body':text[:10000],'labels':{'phishing':int(label=='Phishing Email')},'source':'zenodo_v3','origin':origin,'family':family if family!='ORIGINAL' else 'original:'+str(i),'id':str(i),'language':'en'})
    if expected_count==2000 and (Counter(r['labels']['phishing'] for r in out)!=Counter({0:1000,1:1000}) or Counter(r['origin'] for r in out)!=Counter({'generated_v3':1900,'original_v1':100})):raise ValueError('Publisher class/origin counts mismatch')
    return out

STOP=set('the and you your this that for with from have has are was were will would could please can not our their they about there what when how if is to of in on it as be we he she by at an a'.split())
def likely_english(text):
    # Conservative heuristic, not a validated language detector. Unknowns are excluded from English-specific diagnostics.
    words=re.findall(r"[A-Za-z]+",text[:10000].lower());letters=[c for c in text[:10000] if c.isalpha()]
    return len(words)>=10 and len(letters)>0 and sum(c.isascii() for c in letters)/len(letters)>=.9 and len(set(words)&STOP)>=4 and sum(w in STOP for w in words)/len(words)>=.12

def extract_message(msg):
    s=str(msg.get('Subject',''))[:1000].strip();plain=[];html=[]
    def text_parts(p):
        if p.get_content_disposition()=='attachment' or p.get_filename() or p.get_content_maintype()=='message':return
        if p.is_multipart():
            for child in p.iter_parts():yield from text_parts(child)
        else:yield p
    for p in text_parts(msg):
        typ=p.get_content_type()
        if typ not in ('text/plain','text/html'):continue
        try:
            raw=p.get_payload(decode=True) or b''
            if len(raw)>250000:continue
            text=raw.decode(p.get_content_charset() or 'utf-8',errors='replace')
        except (LookupError,ValueError,TypeError):continue
        (plain if typ=='text/plain' else html).append(text if typ=='text/plain' else html_text(text))
    b='\n'.join(plain or html).strip()[:10000];return s,b

def read_nazario(root,limit=800):
    p=verified_file(root,'phishing-2025');out=[];counts=Counter();box=mailbox.mbox(str(p),factory=lambda f:BytesParser(policy=policy.default).parse(f),create=False)
    try:
        for i,msg in enumerate(box):
            counts['input']+=1;s,b=extract_message(msg);t=(s+'\n'+b).strip()[:10000]
            if len(t)<20:counts['short']+=1;continue
            if not likely_english(t):counts['language_uncertain_or_nonenglish']+=1;continue
            out.append({'text':t,'subject':s,'body':b,'labels':{'phishing':1},'source':'nazario_2025','origin':'hand_classified_archive','family':'nazario:'+str(i),'id':str(i),'language':'en_heuristic'})
    finally:box.close()
    # deterministic cap, not first-N biased by archive order
    out.sort(key=lambda r:hashlib.sha256(r['text'].encode()).hexdigest());counts['eligible']=len(out);out=out[:limit];counts['sampled']=len(out)
    return out,dict(counts)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--acquire',required=True);p.add_argument('--skip-nazario',action='store_true');a=p.parse_args();print(json.dumps(acquire(a.acquire,a.skip_nazario),indent=2))
