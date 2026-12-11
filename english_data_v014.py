"""Bounded offline public-email parsing. No attachment extraction, link visits, or mail delivery."""
import argparse, json, hashlib, mailbox, tarfile, os
from collections import Counter
from pathlib import Path
from email import policy
from email.parser import BytesParser
from english_data_v013 import extract_message, likely_english
from acquire_v09 import digest
from research_v10 import atomic_json
NAZ='https://www.monkey.org/~jose/phishing/'
HAM='https://spamassassin.apache.org/old/publiccorpus/'
SOURCES={
 'phishing-2023':(NAZ,1,'development',1000),
 'phishing-2024':(NAZ,1,'development',1000),
 '20030228_easy_ham.tar.bz2':(HAM,0,'development',1800),
 '20030228_hard_ham.tar.bz2':(HAM,0,'development',300),
 '20050311_spam_2.tar.bz2':(HAM,2,'development',1000),
 '20030228_easy_ham_2.tar.bz2':(HAM,0,'control',1400),
}
MAX_BYTES=40_000_000
MAX_MESSAGE=1_000_000

def acquire(root):
    import requests,time
    root=Path(root);root.mkdir(parents=True,exist_ok=True);mf=root/'PROVENANCE.json'
    old=json.loads(mf.read_text(encoding='utf-8')) if mf.exists() else {};report={}
    for name,(url,label,role,cap) in SOURCES.items():
        p=root/name;tmp=root/(name+'.partial');u=url+name
        if not (p.is_file() and old.get(name,{}).get('sha256')==digest(p) and old[name].get('url')==u):
            for attempt in range(3):
                try:
                    with requests.get(u,stream=True,timeout=(20,90)) as r:
                        r.raise_for_status();n=0
                        with tmp.open('wb') as f:
                            for chunk in r.iter_content(65536):
                                n+=len(chunk)
                                if n>MAX_BYTES:raise ValueError('source too large')
                                f.write(chunk)
                    with tmp.open('rb') as f:magic=f.read(5)
                    if (name.endswith('.bz2') and not magic.startswith(b'BZh')) or (not name.endswith('.bz2') and magic!=b'From '):raise ValueError('archive format mismatch')
                    os.replace(tmp,p);break
                except (OSError,ValueError,requests.RequestException):
                    if attempt==2:
                        report[name]={'status':'UNAVAILABLE'};break
                    time.sleep(3)
            if name in report:continue
        meta={'url':u,'sha256':digest(p),'label':label,'role':role,'license':'CC-BY-4.0' if label==1 else 'Original sender copyrights retained; public offline research corpus only','status':'ACQUIRED'}
        old[name]=meta;report[name]=meta;atomic_json(mf,old);print('ACQUIRED',name,flush=True)
    return report

def parse_archive(path,name):
    url,label,role,cap=SOURCES[name];counts=Counter();rows=[]
    def add(msg):
        counts['input']+=1
        try:s,b=extract_message(msg)
        except (ValueError,TypeError,LookupError):counts['parse_error']+=1;return
        t=(s+'\n'+b).strip()[:10000]
        if len(t)<20:counts['short']+=1;return
        if not likely_english(t):counts['language_uncertain']+=1;return
        rows.append({'text':t,'subject':s,'body':b,'labels':{'class':label},'source':name,'role':role,'origin':'real_email_archive','language':'en_heuristic'})
    if name.endswith('.bz2'):
        with tarfile.open(path,'r:bz2') as tar:
            for m in tar:
                if not m.isfile() or m.size>MAX_MESSAGE or not Path(m.name).name[:5].isdigit():continue
                f=tar.extractfile(m)
                if f is not None:
                    with f:add(BytesParser(policy=policy.default).parsebytes(f.read(MAX_MESSAGE+1)))
    else:
        def factory(f):
            raw=f.read(MAX_MESSAGE+1)
            return None if len(raw)>MAX_MESSAGE else BytesParser(policy=policy.default).parsebytes(raw)
        box=mailbox.mbox(str(path),factory=factory,create=False)
        try:
            for msg in box:
                if msg is None:counts['oversized']+=1;continue
                add(msg)
        finally:box.close()
    rows.sort(key=lambda r:hashlib.sha256(r['text'].encode()).hexdigest());counts['eligible']=len(rows);rows=rows[:cap];counts['sampled']=len(rows)
    return rows,dict(counts)

def load(root):
    root=Path(root);mf=root/'PROVENANCE.json';meta=json.loads(mf.read_text(encoding='utf-8')) if mf.exists() else {};rows=[];audit={}
    for name,(url,label,role,cap) in SOURCES.items():
        p=root/name;m=meta.get(name,{})
        if not p.is_file() or m.get('url')!=url+name or m.get('sha256')!=digest(p):audit[name]={'status':'UNAVAILABLE_OR_UNVERIFIED'};continue
        rr,a=parse_archive(p,name);rows+=rr;audit[name]={'status':'PARSED','counts':a,'sha256':m['sha256'],'role':role,'label':label,'license':m['license']}
    return rows,audit

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--acquire',required=True);a=p.parse_args();print(json.dumps(acquire(a.acquire),indent=2))
