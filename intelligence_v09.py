"""Independent topic, importance and security decisions. Experimental local-only organization.
Uncalibrated model agreement is never represented as validated precision.
"""
import json,re,math
from collections import Counter,defaultdict
from email.utils import parseaddr
import numpy as np
from models_v09 import INTENTS,message_text
from train_v09 import signature,predict_head
from context_nlp import analyze
from decision_pipeline import decide
from quality_audit import metrics
from personalization import sender_key

def auth_observation(m):
    # Stored header is untrusted: even an apparent mx.google.com header can be forged.
    # Do not authenticate from header strings, nor treat them as authoritative reputation.
    h=str((m.get('headers') or {}).get('authentication-results',''))[:8192]
    results={k:sorted(set(re.findall(r'\b'+k+r'\s*=\s*([a-z]+)',h,re.I))) for k in ('spf','dkim','dmarc')}
    return {'reported':results,'trust':'unverified message header; never establishes authenticity'}

def history(rows,m,v,embedding_cache):
    sender=sender_key(m); domain=sender.rsplit('@',1)[-1] if sender else '';examples=[];seen=set();senders=Counter();domains=Counter()
    for r in rows:
        if r['provider']!='Gmail' or r['account']!=m['account'] or r['id']==m['id'] or r['correction'] not in INTENTS:continue
        other=json.loads(r['data']);d=json.loads(r['decision']);key=signature(message_text(other));thread=other.get('thread');group=('thread',thread) if thread else ('text',key)
        if key in seen or group in seen or d.get('risk_evidence') or d.get('context_nlp',{}).get('scam_tier') in ('Possible phishing / scam','Attachment warning'):continue
        seen.update((key,group));a=sender_key(other)
        if a and a==sender:senders[r['correction']]+=1
        if domain and a.rsplit('@',1)[-1]==domain:domains[r['correction']]+=1
        if r['id'] in embedding_cache:
            sim=float(v@embedding_cache[r['id']]);examples.append((r['correction'],sim))
    examples.sort(key=lambda x:-x[1]);return {'sender_confirmed':dict(senders),'domain_confirmed':dict(domains),'nearest_reviewed':examples[:3],'note':'Topic history only, not sender trust or authentication'}

def topic_decision(m,base,nli,emb,hist):
    nli=[(c,float(s)) for c,s in nli if c in INTENTS and math.isfinite(s)];emb=[(c,float(s)) for c,s in emb if c in INTENTS and math.isfinite(s)]
    nli.sort(key=lambda x:-x[1]);emb.sort(key=lambda x:-x[1]);out={'category':base['category'],'candidate':None,'accepted':False,'sources':[],'policy':'experimental reversible local topic assignment; uncalibrated'}
    if len(nli)<2 or len(emb)<2:return out
    c,p=nli[0];e,q=emb[0];margin=p-nli[1][1];em=q-emb[1][1];out.update(candidate=c,nli_score=p,nli_margin=margin,embedding_score=q,embedding_margin=em)
    text=message_text(m);subject=m.get('subject','').strip();body=m.get('body_status'); corroboration=[]
    if c==e:corroboration.append('multilingual embedding agreement')
    if base.get('suggested')==c and base.get('score',0)>=2:corroboration.append('rule evidence')
    if base.get('routing',{}).get('topic')==c and base.get('routing',{}).get('tier')=='provisional':corroboration.append('distribution/intent evidence')
    labels=m.get('gmail_labels') or []
    if (c=='Promotions' and 'CATEGORY_PROMOTIONS' in labels) or (c=='Content and discussions' and 'CATEGORY_FORUMS' in labels):corroboration.append('provider category context')
    personal=hist.get('sender_confirmed',{});near=hist.get('nearest_reviewed',[])
    if personal.get(c,0)>=3 and len(personal)==1:corroboration.append('reviewed sender consistency')
    if near and near[0][0]==c and near[0][1]>=.93:corroboration.append('reviewed semantic neighbour')
    conflict=bool(near and near[0][0]!=c and near[0][1]>=.95) or bool(personal and len(personal)==1 and sum(personal.values())>=3 and c not in personal)
    out['sources']=corroboration
    # Reversible organization, not a claim of validated confidence. Topic and security are intentionally separate.
    full=body=='full'; threshold=.88 if full else .97; gap=.22 if full else .45
    other_support=any(x!='multilingual embedding agreement' for x in corroboration)
    if c!='Other' and len(text)>=12 and p>=threshold and margin>=gap and c==e and em>=.015 and (full or (bool(subject) and other_support)) and not conflict:
        if base['category'] in ('Needs review',c):out.update(category=c,accepted=True)
    # Preserve previous unambiguous category if new model does not robustly contradict; otherwise abstain.
    if base['category']!='Needs review' and c!=base['category'] and p>=.95 and margin>=.4 and c==e and em>=.03:
        out['category']='Needs review';out['reason']='Strong neural disagreement with legacy decision'
    return out

def security_decision(m,base,phish_score=None,head_score=None,head_threshold=None):
    ctx=analyze(m,base);auth=auth_observation(m);tier=ctx['scam_tier'];families=ctx.get('scam_families',{});strong=set(families)&{'credential request','unusual payment request','deceptive identity or link','active link'}
    # Model-only predictions are cautions. Do not turn spam, OTP or reply-to alone into phishing.
    if phish_score is not None and math.isfinite(phish_score) and phish_score>=.95:
        if tier!='Attachment warning' and strong and head_score is not None and head_threshold is not None and head_score>=head_threshold:tier='Possible phishing / scam'
        elif tier in ('No strong indicators','Insufficient evidence'):tier='Caution / verify'
    ctx.update(scam_tier=tier,pretrained_phishing_score=phish_score,public_head_score=head_score,public_head_threshold=head_threshold,authentication=auth,security_completeness=m.get('body_status','unknown'),note='Separate security triage; scores advisory, corpus validation is not Gmail safety assurance')
    return ctx

def evaluate_message(m,base,model,phisher=None,head=None,hist=None,prediction=None):
    nli,emb,v=prediction if prediction is not None else model.predict(m);topic=topic_decision(m,base,nli,emb,hist or {});d=dict(base);d['category']=topic['category'];d['status']='needs review' if d['category']=='Needs review' else 'accepted';d['suggested']=d['category'] if d['category']!='Needs review' else (topic['candidate'] or d['suggested'])
    if d['category']=='Needs review' and topic.get('candidate'):
        d['routing']={'topic':topic['candidate'],'tier':'weak suggestion','policy':'v0.9 neural suggestion; not accepted'}
        d['review_reasons']=list(dict.fromkeys(d.get('review_reasons',[])+['Neural agreement/coverage gate not met']))
    if d['category']!='Needs review':
        d['routing']={'topic':d['category'],'tier':'accepted','policy':'v0.9 experimental topic classification'};d['review_reasons']=[]
    ph=phisher.score(m) if phisher else None;hs=predict_head(head,v) if head else None
    d['context_nlp']=security_decision(m,d,ph,hs,head['threshold'] if head and head.get('report',{}).get('test',{}).get('fpr_upper_95',1)<=.01 and (head['report']['test'].get('recall') or 0)>=.80 else None)
    # Use contextual ranking; neural intent scores inform ranking but do not override missing information.
    try:
        from context_nlp import DESCRIPTIONS
        d['context_nlp']['semantic_context']=model.nli.predict_descriptions(m.get('subject',''),m.get('body',''),DESCRIPTIONS)
        d['context_nlp']['semantic_status']='multilingual advisory'
        scores=dict(d['context_nlp']['semantic_context']);ctx=d['context_nlp']; rank={'Unknown':0,'Low / informational':1,'Normal':2,'Important':3,'High':4}.get(ctx['priority'],0)
        ctx['importance_rank']=rank*100+round(10*max(scores.get('Action required',0),scores.get('Time sensitive',0))) if rank else 0
    except Exception:d['context_nlp']['semantic_status']='unavailable'
    d['v09']={'topic':topic,'nli':nli,'embeddings':emb[:3],'personalization':hist or {},'annotation_priority':int(d['category']=='Needs review')*30+int(d['context_nlp']['scam_tier']=='Possible phishing / scam')*100+int(d['context_nlp']['scam_tier']=='Caution / verify')*10}
    return d

def run(db,root,device='cpu',head_path=None):
    from pathlib import Path
    from models_v09 import TopicModel,Embeddings,PhishingModel,SemanticClassifier
    from acquire_v09 import digest,verify
    root=Path(root)
    for name in ('nli','embedding','phishing'): verify(root/name,name)
    model=TopicModel(SemanticClassifier(root/'nli',device),Embeddings(root/'embedding',device));phisher=PhishingModel(root/'phishing',device)
    head=json.loads(Path(head_path).read_text()) if head_path else None
    if head and (head.get('schema')!='mailsense-public-head-v1' or head.get('embedding_sha256')!=digest(root/'embedding'/'model.safetensors')):raise ValueError('Head embedding provenance mismatch')
    rows=db.execute('SELECT * FROM messages').fetchall();n=0
    # Account-keyed caches prevent ID collisions across accounts.
    caches=defaultdict(dict)
    for r in rows:
        if r['provider']=='Gmail' and r['correction'] in INTENTS:
            m=json.loads(r['data']);caches[r['account']][r['id']]=model.embed.encode([message_text(m)])[0]
    clusters=defaultdict(list)
    for r in rows:
        if r['provider']!='Gmail' or r['correction'] is not None:continue
        m=json.loads(r['data']);old=json.loads(r['decision']);base=decide(m);prediction=model.predict(m);v=prediction[2];hist=history(rows,m,v,caches[r['account']]);d=evaluate_message(m,base,model,phisher,head,hist,prediction)
        cluster_key=(r['account'],sender_key(m));sig=signature(message_text(m));members=clusters[cluster_key];match=next((entry for entry in members if entry[0]==sig or float(entry[1]@v)>=.96),None) if cluster_key[1] else None
        if match is None:
            match=(sig,v,len(members)+1);members.append(match)
        d['v09']['template_cluster']=match[2] if cluster_key[1] else None
        t=d['v09']['topic'];features=[t[k] for k in ('nli_score','nli_margin','embedding_score','embedding_margin')] if 'nli_score' in t else None
        d['v09']['initial']=old.get('v09',{}).get('initial',{'baseline':old['category'],'decision':d['category'],'candidate':t['candidate'],'features':features});
        if 'pilot' in old:d['pilot']=old['pilot']
        db.execute('UPDATE messages SET decision=? WHERE provider=? AND account=? AND id=?',(json.dumps(d),r['provider'],r['account'],r['id']));n+=1
        print('Processed',n,'Gmail messages',flush=True)
    db.commit();print('v0.9 local experimental run complete. No mailbox changes.')

def report(rows):
    counts=Counter();categories=Counter();risks=Counter();priority=Counter();transitions=Counter();pairs=[];baseline=[];uncertainty=Counter()
    for r in rows:
        if r['provider']!='Gmail':continue
        d=json.loads(r['decision']);v=d.get('v09',{});initial=v.get('initial');counts['gmail']+=1;counts['review_pending']+=not r['correction'] and d['category']=='Needs review';counts['scored']+=bool(initial);categories[r['correction'] or d['category']]+=1;risks[d.get('context_nlp',{}).get('scam_tier','Not evaluated')]+=1;priority[d.get('context_nlp',{}).get('priority','Not evaluated')]+=1
        if initial:
            transitions[initial['baseline']+' -> '+initial['decision']]+=1
            if r['correction']:pairs.append((initial['decision'],r['correction']));baseline.append((initial['baseline'],r['correction']))
        if d['category']=='Needs review':uncertainty['model disagreement or insufficient evidence']+=1
    return {'counts':dict(counts),'categories':dict(categories),'risk':dict(risks),'priority':dict(priority),'initial_transitions':dict(transitions),'baseline_on_confirmed':metrics(baseline),'v09_on_confirmed':metrics(pairs),'uncertainty':dict(uncertainty),'note':'Uncalibrated experimental topic decisions; confirmed subset descriptive, no production accuracy or phishing FPR claim. No message text.'}
