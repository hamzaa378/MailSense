import json
from learning import reviewed,model_text
from reliability import evaluate


def run(db,boost=False,shadow=False):
    records=db.execute('SELECT * FROM messages').fetchall()
    model,report=evaluate(reviewed(records),boost)
    print(json.dumps(report,indent=2))
    if not shadow: return
    # Never mutate an accepted category or correction. Scores are advisory only.
    known_texts=set()
    known_threads=set()
    for r in records:
        if r['correction'] is None: continue
        m=json.loads(r['data']); known_texts.add(model_text(m['subject'],m['body']).casefold())
        if m.get('thread'): known_threads.add((r['provider'],r['account'],m['thread']))
    with db:
        for r in records:
            if r['correction'] is not None or r['provider']=='Demo': continue
            m=json.loads(r['data']); d=json.loads(r['decision']); t=model_text(m['subject'],m['body'])
            if t.casefold() in known_texts or (r['provider'],r['account'],m.get('thread')) in known_threads:
                d['reliability']={'category':'Needs review','reasons':['Reviewed duplicate or thread; excluded from independent prediction']}
            elif d.get('risk_evidence'):
                d['reliability']={'category':'Needs review','reasons':['Security indicators require manual review']}
            else: d['reliability']=model.proposal(t)
            db.execute('UPDATE messages SET decision=? WHERE provider=? AND account=? AND id=?',(json.dumps(d),r['provider'],r['account'],r['id']))
