"""Independent human annotations in the existing encrypted vault. No provider operations or raw exports."""
import argparse,json,hashlib,re
from collections import Counter
from data_v011a import TOPICS,PRIORITY,SECURITY
SCHEMA='CREATE TABLE IF NOT EXISTS annotations_v011a (provider TEXT, account TEXT, id TEXT, content_hash TEXT, annotation TEXT NOT NULL, PRIMARY KEY(provider,account,id,content_hash))'
LANG=('en','hi','ta','ar','mixed','other','unknown')
ACTION=('reply','perform action','review','none','unknown')
def fingerprint(m):return hashlib.sha256(json.dumps([m.get(k,'') for k in ('subject','body','sender','date','thread','body_status')],ensure_ascii=False).encode()).hexdigest()
def validate(a):
    if set(a)!= {'topics','importance','security','language','action'} or not isinstance(a['topics'],list) or set(a['topics'])-set(TOPICS) or a['importance'] not in (None,*PRIORITY) or a['security'] not in (None,*SECURITY) or a['language'] not in LANG or a['action'] not in ACTION:raise ValueError('Invalid annotation')
    return a
def save(db,row,a):
    if row['provider']!='Gmail':raise ValueError('Only real Gmail records may be annotated')
    m=json.loads(row['data']);db.execute(SCHEMA);db.execute('INSERT OR REPLACE INTO annotations_v011a VALUES (?,?,?,?,?)',(row['provider'],row['account'],row['id'],fingerprint(m),json.dumps(validate(a),ensure_ascii=False)));db.commit()
def get(db,row):
    m=json.loads(row['data']);db.execute(SCHEMA);r=db.execute('SELECT annotation FROM annotations_v011a WHERE provider=? AND account=? AND id=? AND content_hash=?',(row['provider'],row['account'],row['id'],fingerprint(m))).fetchone();return json.loads(r[0]) if r else None
def report(db):
    rows=db.execute("SELECT * FROM messages WHERE provider='Gmail'").fetchall();labels=[get(db,r) for r in rows];valid=[a for a in labels if a];return {'gmail':len(rows),'annotated':len(valid),'topic_labelled':sum(bool(a['topics']) for a in valid),'importance_labelled':sum(a['importance'] is not None for a in valid),'security_labelled':sum(a['security'] is not None for a in valid),'languages':dict(Counter(a['language'] for a in valid)),'note':'Human annotations on current content only; no automatic predictions used as truth; no email text exported.'}
def choose(prompt,options,multiple=False,blank=None):
    while True:
        print(prompt);print(' | '.join(f'{i+1} {x}' for i,x in enumerate(options)));s=input('Number(s), blank=unknown, q=quit: ').strip()
        if s.casefold()=='q':raise KeyboardInterrupt
        if not s:return blank
        try:
            ids=[int(x.strip())-1 for x in s.split(',')];
            if any(i<0 or i>=len(options) for i in ids) or (not multiple and len(ids)!=1):raise ValueError
            return [options[i] for i in sorted(set(ids))] if multiple else options[ids[0]]
        except ValueError:print('Invalid choice')
def display(s):return ''.join(c if c in '\n\t' or c.isprintable() else '?' for c in str(s))
def session(db,limit):
    rows=db.execute("SELECT * FROM messages WHERE provider='Gmail' ORDER BY account,id").fetchall();pending=[r for r in rows if get(db,r) is None]
    for r in pending[:limit]:
        m=json.loads(r['data']);print('\n--- Local message ---\n'+display(m.get('subject',''))+'\n'+display(m.get('body',''))[:12000]);print('Do not follow links or open attachments. Skip uncertain labels.');
        try:
            a={'topics':choose('Topic(s)',TOPICS,True,[]),'importance':choose('Importance',PRIORITY),'security':choose('Security (only if known; do not guess)',SECURITY),'language':choose('Language',LANG,blank='unknown'),'action':choose('Required action',ACTION,blank='unknown')}
        except (KeyboardInterrupt,EOFError):break
        save(db,r,a)
    print(json.dumps(report(db),indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument('cmd',choices=['annotate','report']);p.add_argument('--limit',type=int,default=11);a=p.parse_args();from app import connect
    db=connect()
    try:
        if a.cmd=='annotate':session(db,max(0,a.limit))
        else:print(json.dumps(report(db),indent=2))
    finally:db.close()
if __name__=='__main__':main()
