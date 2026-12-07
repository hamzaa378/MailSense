"""Aggregate-only comparison against user-confirmed labels; descriptive, not held-out validation."""
import json
from collections import Counter
from classifier import classify
from decision_pipeline import decide

def metrics(predictions):
    n=len(predictions); accepted=[(p,y) for p,y in predictions if p!='Needs review']; correct=sum(p==y for p,y in accepted)
    return {'reviewed_examples':n,'accepted':len(accepted),'wrong_accepted':len(accepted)-correct,'abstained':n-len(accepted),'coverage':len(accepted)/n if n else None,'accepted_precision':correct/len(accepted) if accepted else None}

def audit(rows):
    pairs=[]; updated=[]; current=[]; base=[]; counts=Counter(); reasons=Counter(); routes=Counter()
    for r in rows:
        if r['provider']!='Gmail':continue
        m=json.loads(r['data']);d=json.loads(r['decision']);counts['gmail_messages']+=1;counts['body_'+m.get('body_status','legacy_unknown')]+=1
        counts['risk_indicators']+=bool(d.get('risk_evidence'));counts['pending_review']+=not r['correction'] and d['category']=='Needs review'
        if not r['correction'] and d['category']=='Needs review':
            routes[d.get('routing',{}).get('tier','unresolved')]+=1
            for reason in d.get('review_reasons',[]):
                if reason in ('Insufficient topical evidence','Competing categories or weak separation','No independent corroborating evidence','Multiple substantial topics','Complete current body unavailable','Risk indicators require review','Independent intent signatures conflict','No current message body available'): reasons[reason]+=1
                else: reasons['Other safeguard']+=1
        if not r['correction']:continue
        y=r['correction'];base.append((classify(m['subject'],m['body'],m['sender'],m.get('headers')).category,y));pairs.append((decide(m,legacy=True)['category'],y));updated.append((decide(m)['category'],y));current.append((d['category'],y))
    return {'counts':dict(counts),'baseline_rules':metrics(base),'v06_rules_without_sender_history':metrics(pairs),'v07_rules_without_sender_history':metrics(updated),'pending_review_reason_counts':dict(reasons),'pending_review_routing_tiers':dict(routes),'stored_decisions':metrics(current),'note':'Descriptive on manually reviewed Gmail records only; reviewed subset may be biased; no independent accuracy claim. No raw email content.'}
