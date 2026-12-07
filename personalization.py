"""Account-local, review-only contextual intelligence. No self-training or label promotion."""
import json,re
from collections import defaultdict,Counter
from email.utils import parseaddr
from learning import model_text,LABELS

def sender_key(m):
    a=parseaddr(m.get('sender',''))[1].strip().casefold()
    return a if '@' in a else ''

def tokens(text): return set(re.findall(r'\b\w+\b',text.casefold()))

def profile(rows):
    # Ignore risk-flagged, demo and unreviewed records. Collapse near-identical templates within sender.
    result=defaultdict(list)
    for r in rows:
        if r['provider']=='Demo' or r['correction'] not in LABELS: continue
        m=json.loads(r['data']); d=json.loads(r['decision']); sender=sender_key(m)
        if not sender or d.get('risk_evidence'): continue
        t=tokens(model_text(m.get('subject',''),m.get('body','')))
        if len(t)<5: continue
        result[(r['provider'],r['account'],sender)].append((r['id'],m.get('thread'),r['correction'],t))
    return result

def similarity(a,b): return len(a&b)/max(1,len(a|b))

def contextual(m,d,profiles):
    d=dict(d); t=tokens(model_text(m.get('subject',''),m.get('body','')))
    entries=profiles.get((m['provider'],m['account'],sender_key(m)),[])
    distinct=[]; thread_labels=set(); near=set()
    for mid,thread,label,other in entries:
        if mid==m['id']: continue
        if thread and thread==m.get('thread'): thread_labels.add(label)
        if similarity(t,other)>=.85: near.add(label)
        if not any(label==l and (thread and thread==th or similarity(other,tok)>=.85) for _,th,l,tok in distinct): distinct.append((mid,thread,label,other))
    counts=Counter(l for _,_,l,_ in distinct); total=sum(counts.values()); suggestion=None
    if total>=3 and len(counts)==1: suggestion=next(iter(counts))
    d['context']={'sender_reviewed_distinct':total,'sender_suggestion':suggestion,'thread_categories':sorted(thread_labels),'near_template_categories':sorted(near),'advisory_only':True}
    # Sender history never authorizes a category. Conflict may veto a rule acceptance.
    if (suggestion and suggestion!=d['suggested']) or any(l!=d['suggested'] for l in near|thread_labels):
        d['category']='Needs review'; d['status']='needs review'; d['review_reasons']=list(dict.fromkeys(d['review_reasons']+['Reviewed sender/thread/template context disagrees']))
    return d

SUBTYPES={'Academic':{'Examination':r'\bexam(?:ination)?\b','Assignment':r'\bassignment\b','Registration':r'\bregistration\b'},'Shopping':{'Delivery':r'\b(?:shipment|delivery|tracking)\b','Order':r'\b(?:order confirmation|order number)\b'},'Security':{'Verification':r'\b(?:verification code|one.time password|otp)\b','Account alert':r'\b(?:new login|security alert|password reset)\b'},'Job and career':{'Interview':r'\binterview\b','Application':r'\bapplication\b'},'Finance':{'Invoice':r'\binvoice\b','Statement':r'\bstatement\b'},'Travel':{'Flight':r'\b(?:flight|boarding pass)\b','Hotel':r'\b(?:hotel|accommodation)\b'}}

def enrich(m,d):
    d=dict(d); text=model_text(m.get('subject',''),m.get('body',''))
    matches=[k for k,p in SUBTYPES.get(d['suggested'],{}).items() if re.search(p,text,re.I)]
    d['subcategory_suggestions']=matches; d['topic_suggestions']=list(dict.fromkeys([d['suggested']]+d.get('secondary_categories',[]))) if d['suggested']!='Other' else []
    return d

def review_priority(d):
    # Priority for annotation, not message urgency. Security cases first.
    return 100*bool(d.get('risk_evidence'))+30*(d.get('status')=='needs review')+10*bool(d.get('context',{}).get('near_template_categories'))+max(0,5-d.get('margin',0))
