"""v0.8 opt-in Gmail topic classifier. Topic evidence is not authentication.
The pilot never writes to Gmail and preserves all security/quality vetoes.
"""
import re,json,math
from collections import Counter
from text_processing import normalized_subject,topical_body,normalize
from classifier import CATEGORIES
from quality_audit import metrics
EXTRA=('Account onboarding','Greetings','Content and discussions')
LABELS=tuple(CATEGORIES)+('Other',)+EXTRA

def classify_pilot(m,d,semantic=None):
    d=dict(d); d['pilot']={'baseline':d['category'],'decision':d['category'],'candidate':None,'sources':[],'policy':'v0.8 experimental; not calibrated'}
    if m.get('provider')!='Gmail': return d
    s=normalized_subject(m.get('subject','')).casefold(); b=topical_body(m.get('body','')).casefold()
    b='\n'.join(x for x in b.splitlines() if x.strip()!=s)
    headers={str(k).lower():str(v) for k,v in (m.get('headers') or {}).items()}; labels=m.get('gmail_labels') or []
    sender=m.get('sender','').casefold(); evidence={}
    def add(cat,source): evidence.setdefault(cat,set()).add(source)
    def has(p,t): return bool(re.search(p,t,re.I))
    # Intent and delivery purpose, not just the subject's discussed topic.
    if has(r'\b(?:verify (?:your )?email|confirm (?:your )?email|verification code|one.time (?:code|password)|otp)\b|सत्यापन कोड|ओटीपी',s):
        add('Security','subject intent')
        if has(r'(?<!\d)\d{4,8}(?!\d)',s): add('Security','code in verification subject')
        if has(r'\b(?:verify|confirm|enter|use|code|registration|expires)\b|कोड|सत्यापन',b): add('Security','body corroboration')
    if has(r'\b(?:shop .{0,40}offers?|festive offers?|special offers?|sale|discount|exclusive deals?)\b|त्योहारी ऑफर|विशेष ऑफर',s):
        add('Promotions','subject intent')
        if 'CATEGORY_PROMOTIONS' in labels: add('Promotions','provider category')
        if has(r'\b(?:shop|buy|discount|coupon|offer|collection|save)\b|छूट|खरीद',b): add('Promotions','body corroboration')
    if has(r'\b(?:ticket|boarding pass|itinerary|reservation)\b',s):
        add('Travel','subject intent')
        if has(r'\b(?:passenger|pnr|departure|airline|flight|boarding|train number|booking reference)\b',b): add('Travel','body corroboration')
    if has(r'\b(?:welcome to|getting started with|thanks for signing up|your new account)\b',s):
        add('Account onboarding','subject intent')
        if has(r'\b(?:get started|your account|first steps|sign(?:ed)? up|onboarding|set up|start using|tutorial)\b',b): add('Account onboarding','body corroboration')
        if 'CATEGORY_UPDATES' in labels: add('Account onboarding','provider category')
    if has(r'\b(?:happy .{0,55}(?:national day|eid|etihad|diwali|christmas|new year)|eid mubarak|season.s greetings|happy birthday)\b|शुभकामनाएँ|मुबारक',s):
        add('Greetings','subject intent')
        if has(r'\b(?:wish(?:ing|es)?|celebrat\w*|greetings|joy|happy|national day)\b|शुभकामनाएँ|बधाई',b): add('Greetings','body corroboration')
    # Distribution signals: arbitrary sender names never establish trust.
    list_header=bool(headers.get('list-id') or headers.get('list-unsubscribe'))
    publisher=has(r'\b(?:suggested spaces|recommended stories|daily digest|weekly digest|newsletter|forum notifications|community digest)\b',sender)
    content_body=has(r'\b(?:read more|read the full|view (?:the )?(?:answer|post|discussion)|recommended|new answer|unsubscribe|manage preferences)\b|और पढ़ें|पूरा पढ़ें|जवाब|उत्तर|चर्चा',b)
    if publisher: add('Content and discussions','distribution sender pattern')
    if list_header: add('Content and discussions','mailing-list metadata')
    if 'CATEGORY_FORUMS' in labels: add('Content and discussions','provider category')
    if content_body: add('Content and discussions','body distribution cue')
    # Content distribution is broad; avoid overriding explicit commerce/transaction categories.
    if any(c in evidence for c in ('Security','Promotions','Travel','Account onboarding','Greetings')): evidence.pop('Content and discussions',None)
    if semantic and len(semantic)>=2:
        sc,score=semantic[0]; margin=score-semantic[1][1]
        # Semantic score may corroborate explicit evidence, never initiate an acceptance.
        if sc in evidence and math.isfinite(score) and math.isfinite(margin) and score>=.90 and margin>=.30:
            add(sc,'experimental semantic agreement')
    ranked=sorted(evidence,key=lambda c:(-len(evidence[c]),c))
    candidate=ranked[0] if ranked else None
    p=d['pilot']; p['candidate']=candidate; p['sources']=sorted(evidence.get(candidate,set())); p['candidates']=[{'category':c,'sources':sorted(evidence[c])} for c in ranked]
    if d['category']!='Needs review' or not candidate: return d
    # Distinct evidence, no competing substantive signatures, no reply/forward, full body, and no security/context veto.
    sources=evidence[candidate]; strong=len(sources)>=2 and len(ranked)==1
    if candidate=='Content and discussions': strong=strong and (publisher or 'CATEGORY_FORUMS' in labels) and (list_header or content_body)
    else: strong=strong and 'subject intent' in sources and bool(sources-{'subject intent','experimental semantic agreement'})
    if candidate=='Security': strong=strong and ('body corroboration' in sources or 'code in verification subject' in sources)
    blocked=bool(d.get('risk_evidence') or m.get('body_status')!='full' or not b.strip() or re.match(r'^\s*(?:re|fw|fwd|aw|wg)\s*:',normalize(m.get('subject','')),re.I))
    old=d.get('review_reasons',[])
    allowed={'Insufficient topical evidence','Competing categories or weak separation','No independent corroborating evidence'}
    if set(old)-allowed: blocked=True
    if d.get('secondary_categories') or (d.get('score',0)>=4 and d.get('suggested')!=candidate): blocked=True
    # Existing NLI model knows only legacy taxonomy; it can veto legacy candidates, not new categories.
    ranks=d.get('shadow',{}).get('semantic',[])
    if candidate in CATEGORIES and len(ranks)>=2 and ranks[0][0]!=candidate and ranks[0][1]>=.85 and ranks[0][1]-ranks[1][1]>=.2: blocked=True
    if strong and not blocked:
        d['category']=candidate; d['suggested']=candidate; d['status']='accepted'; d['engine']='gmail-pilot-v0.8'; d['review_reasons']=[]
        d['routing']={'topic':candidate,'tier':'accepted','policy':'v0.8 experimental topic decision'}
        p['decision']=candidate; p['previous_review_reasons']=old
    return d

def run(db,model_dir=None,device='cpu'):
    from integrated import combined
    from semantic import SemanticClassifier
    from personalization import profile
    rows=db.execute('SELECT * FROM messages').fetchall(); profiles=profile(rows)
    sem=SemanticClassifier(model_dir,device) if model_dir else None
    n=0
    with db:
        for r in rows:
            if r['provider']!='Gmail' or r['correction'] is not None: continue
            m=json.loads(r['data']); old=json.loads(r['decision']); base=combined(m,profiles,sem)
            extra=[]
            if sem is not None:
                from semantic import DESCRIPTIONS
                descriptions=dict(DESCRIPTIONS, **{'Account onboarding':'welcoming a new user to a digital service and helping them set up their account','Greetings':'a holiday, festival, national day or personal celebration greeting','Content and discussions':'a published article, recommended discussion, community post or content digest'})
                try: extra=sem.predict_descriptions(m['subject'],m['body'],descriptions)
                except Exception:
                    base['category']='Needs review'; base['status']='needs review'; base['review_reasons'].append('Expanded semantic inference failed')
            d=classify_pilot(m,base,extra); d['pilot']['expanded_semantic']=extra
            from context_nlp import analyze
            d['context_nlp']=analyze(m,d,sem)
            # Freeze the initial prediction for subsequent human-confirmed comparison.
            d['pilot']['initial']=old.get('pilot',{}).get('initial',{'baseline':d['pilot']['baseline'],'decision':d['category']})
            db.execute('UPDATE messages SET decision=? WHERE provider=? AND account=? AND id=?',(json.dumps(d),r['provider'],r['account'],r['id'])); n+=1
    print(f'v0.8 experimental classification completed for {n} Gmail messages; no provider changes.')

def report(rows):
    counts=Counter(); baseline=[]; pilot=[]; transitions=Counter(); priorities=Counter(); scam_tiers=Counter()
    for r in rows:
        if r['provider']!='Gmail': continue
        d=json.loads(r['decision']); p=d.get('pilot',{}); initial=p.get('initial'); counts['gmail']+=1
        counts['risk_indicators']+=bool(d.get('risk_evidence')); counts['review_pending']+=not r['correction'] and d['category']=='Needs review'
        counts['pilot_scored']+=bool(initial)
        priorities[d.get('context_nlp',{}).get('priority','Not evaluated')]+=1
        scam_tiers[d.get('context_nlp',{}).get('scam_tier','Not evaluated')]+=1
        if initial:
            transitions[initial['baseline']+' -> '+initial['decision']]+=1
            if r['correction'] is not None:
                baseline.append((initial['baseline'],r['correction'])); pilot.append((initial['decision'],r['correction']))
    return {'counts':dict(counts),'initial_prediction_transitions':dict(transitions),'context_priority':dict(priorities),'scam_triage':dict(scam_tiers),'baseline_on_confirmed':metrics(baseline),'pilot_on_confirmed':metrics(pilot),'note':'Initial predictions frozen before correction. Descriptive pilot only; representative independent validation required. No message text.'}
