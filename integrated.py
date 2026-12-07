"""One local pass for experimental model evidence; never promotes a rule rejection."""
import json
from collections import Counter
from decision_pipeline import decide
from personalization import profile
from learning import model_text, reviewed, LABELS
from shadow import combine

def combined(m,profiles,semantic=None,ensemble=None,exclude=False):
    d=decide(m,profiles)
    if semantic is not None:
        try: d=combine(d,[],semantic.predict(m['subject'],m['body']))
        except Exception:
            d['shadow']={'status':'semantic inference failed; review required'}
            d['category']='Needs review';d['status']='needs review';d['review_reasons'].append('Semantic inference failed')
    if ensemble is not None:
        if exclude or d['risk_evidence']:
            p={'category':'Needs review','reasons':['Related reviewed example or security review required']}
        else:
            try: p=ensemble.proposal(model_text(m['subject'],m['body']))
            except Exception: p={'category':'Needs review','reasons':['Ensemble inference failed']}
        d['reliability']=p
        # A validated contradictory proposal can veto, not promote; abstention also vetoes
        # when an ensemble was explicitly requested for the combined pass.
        if p['category']!=d['suggested']:
            d['category']='Needs review';d['status']='needs review';d['review_reasons'].append('Ensemble did not corroborate the rule category')
    if m.get("provider")=="Gmail":
        from topic_routing import route
        d["routing"]=route(m,d)
    return d

def run(db,model_dir=None,device='cpu',ensemble_requested=False,boost=False):
    from semantic import SemanticClassifier
    from reliability import evaluate
    rows=db.execute('SELECT * FROM messages').fetchall(); profiles=profile(rows)
    sem=SemanticClassifier(model_dir,device) if model_dir else None
    ensemble=None
    if ensemble_requested:
        ensemble,report=evaluate(reviewed(rows),boost)
        # Aggregate metrics only: no raw training emails printed.
        print(json.dumps(report,indent=2))
    known_text=set(); known_threads=set()
    for r in rows:
        if r['correction'] is not None:
            m=json.loads(r['data']); known_text.add(model_text(m['subject'],m['body']).casefold())
            if m.get('thread'): known_threads.add((r['provider'],r['account'],m['thread']))
    n=0
    with db:
        for r in rows:
            if r['correction'] is not None: continue
            m=json.loads(r['data']); excluded=model_text(m['subject'],m['body']).casefold() in known_text or (r['provider'],r['account'],m.get('thread')) in known_threads
            d=combined(m,profiles,sem,ensemble,excluded)
            db.execute('UPDATE messages SET decision=? WHERE provider=? AND account=? AND id=?',(json.dumps(d),r['provider'],r['account'],r['id']));n+=1
    print(f'Combined local pass: {n} uncorrected messages; no mailbox changes.')

def summary(rows):
    totals=Counter(); cats=Counter(); providers=Counter(); scans=Counter()
    for r in rows:
        d=json.loads(r['decision']); totals['messages']+=1; providers[r['provider']]+=1; cats[r['correction'] or d['category']]+=1
        totals['reviewed']+=bool(r['correction']); totals['needs_review']+=not r['correction'] and d['category']=='Needs review'; totals['risk_indicators']+=bool(d['risk_evidence']); scans[d.get('mailguard',{}).get('status','not_requested')]+=1
    return dict(totals=dict(totals),categories=dict(cats),providers=dict(providers),scan_status=dict(scans),note='Counts, not measured classification accuracy.')
