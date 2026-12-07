"""Local shadow evaluation and suggestions. Never alters corrections or provider mail."""
import json, math
from learning import reviewed, readiness, fit, rank_ml, model_text, LABELS, evaluate

def combine(d,ml,semantic):
    d=dict(d); d['shadow']={'supervised':ml,'semantic':semantic,'status':'experimental suggestions only; scores not calibrated'}
    # Conflict can veto a rule decision; agreement cannot promote an uncertain one.
    for name,rank in [('supervised',ml),('semantic',semantic)]:
        if not rank: continue
        c,p=rank[0]; margin=p-rank[1][1] if len(rank)>1 else 0
        if c in LABELS and math.isfinite(p) and p>=.85 and margin>=.2 and c!=d['suggested']:
            d['category']='Needs review'; d['status']='needs review'; d['review_reasons']=list(d.get('review_reasons',[]))+[f'Experimental {name} disagrees with rule suggestion']
    return d

def run(db,model_path=None,device='cpu',supervised=False):
    from decision_pipeline import decide
    from personalization import profile
    records=db.execute('SELECT * FROM messages ORDER BY rowid').fetchall(); model=None; sem=None; profiles=profile(records)
    if supervised:
        examples=reviewed(records); ready,counts,groups=readiness(examples)
        print('Reviewed counts:',counts,'independent groups:',groups)
        if not ready: raise ValueError('Not ready: need >=20 reviewed examples and >=5 independent groups per represented category, at least two categories')
        print('Exploratory held-out evaluation:',json.dumps(evaluate(examples)))
        model=fit(examples)
    if model_path:
        from semantic import SemanticClassifier
        sem=SemanticClassifier(model_path,device)
    if not model and not sem: raise ValueError('Choose --supervised and/or --model-dir')
    # Do not score training examples (including duplicates); only unreviewed records.
    reviewed_text={model_text(json.loads(r['data']).get('subject',''),json.loads(r['data']).get('body','')).casefold() for r in records if r['correction'] is not None}
    n=0
    with db:
        for r in records:
            if r['correction'] is not None: continue
            m=json.loads(r['data']); t=model_text(m['subject'],m['body']); d=decide(m,profiles)
            ml=rank_ml(model,t) if model and t.casefold() not in reviewed_text else []
            scores=sem.predict(m['subject'],m['body']) if sem else []
            d=combine(d,ml,scores)
            if m.get("provider")=="Gmail":
                from topic_routing import route
                d["routing"]=route(m,d)
            db.execute('UPDATE messages SET decision=? WHERE provider=? AND account=? AND id=?',(json.dumps(d),r['provider'],r['account'],r['id'])); n+=1
    print(f'Shadow-reviewed {n} uncorrected messages; mailbox and manual corrections unchanged.')
