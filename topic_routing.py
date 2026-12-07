"""Provisional Gmail routing, separate from authoritative classification and risk.
No sender/domain allowlists; no remote requests; no uncalibrated model promotion.
"""
import re
from text_processing import normalized_subject, topical_body, normalize

# Routing-only extensions. Existing training taxonomy and saved corrections unchanged.
TOPICS=('Account onboarding','Content and discussions','Greetings')
SIGNALS=(
 ('Security',r'\b(?:verify (?:your )?email|confirm (?:your )?email|verification code|security alert|sign.in alert|otp)\b',r'\b(?:verification code|enter .{0,25}code|use .{0,25}code|code .{0,20}(?:valid|expir)|confirm .{0,30}(?:email|address)|verify .{0,30}(?:email|address)|new device|account activity|signed in|sign.in attempt|new login)\b'),
 ('Promotions',r'\b(?:shop .{0,40}offers?|festive offers?|sale|discount|special offer|exclusive deal)\b',r'\b(?:shop now|shop today|explore (?:our |the )?(?:offers|collection)|offers? .{0,35}(?:valid|ends|available)|discount|coupon|promo code|save up to|selected items|terms apply)\b|\d+\s*%\s*off'),
 ('Travel',r'\b(?:ticket|boarding pass|itinerary|reservation)\b',r'\b(?:passenger|pnr|flight number|departure|boarding|airline|train number|booking reference|hotel check.in)\b'),
 ('Account onboarding',r'\b(?:welcome to|getting started with|thanks for signing up|your new account)\b',r'\b(?:get started|your account|first steps|sign(?:ed)? up|onboarding|set up your|create your first|start using)\b'),
 ('Content and discussions',r'\?|\b(?:recommended (?:for you|stories|reads)|new answer|new post|top stories|daily digest)\b|(?:क्यों|कैसे|क्या)',r'\b(?:read (?:more|the full|the answer)|new answer|view (?:the )?(?:answer|post|discussion)|recommended|follow (?:this|the) topic|read on)\b|(?:और पढ़ें|पूरा पढ़ें|जवाब|उत्तर|चर्चा)'),
 ('Greetings',r'\b(?:happy .{0,45}(?:national day|eid|etihad|diwali|christmas|new year)|eid mubarak|season.s greetings|happy birthday)\b|(?:शुभकामनाएँ|मुबारक)',r'\b(?:wishing you|best wishes|warm wishes|celebrate|greetings|joy and happiness)\b|(?:शुभकामनाएँ|मुबारक|बधाई)'),
 ('Security',r'(?:सत्यापन कोड|ओटीपी|सुरक्षा अलर्ट)',r'(?:कोड दर्ज करें|कोड का उपयोग|कोड साझा न करें|नया डिवाइस)'),
 ('Promotions',r'(?:विशेष ऑफर|त्योहारी ऑफर|छूट|सेल)',r'(?:अभी खरीदें|ऑफर समाप्त|कूपन|तक की छूट)'),
)

def route(m,d):
    """Rank *suggestions*, not probabilities. Do not modify any decision fields."""
    subject=normalized_subject(m.get('subject','')).casefold()
    body=topical_body(m.get('body','')).casefold()
    body='\n'.join(x for x in body.splitlines() if x.strip()!=subject)
    headers={str(k).lower():str(v) for k,v in (m.get('headers') or {}).items()}
    labels=m.get('gmail_labels') or []
    scores={}; reasons={}
    def add(cat,n,reason):
        if not cat or cat in ('Other','Needs review'): return
        scores[cat]=scores.get(cat,0)+n; reasons.setdefault(cat,[]).append(reason)
    for cat,sp,bp in SIGNALS:
        a=re.search(sp,subject); b=re.search(bp,body)
        if a: add(cat,3,'Subject intent')
        if b and a and a.group()!=b.group(): add(cat,3,'Distinct body cue')
    # List metadata can corroborate content delivery, never establish a category by itself.
    if 'Content and discussions' in scores and (headers.get('list-id') or 'CATEGORY_FORUMS' in labels): add('Content and discussions',1,'Mailing-list context')
    if 'Promotions' in scores and 'CATEGORY_PROMOTIONS' in labels: add('Promotions',1,'Gmail category hint')
    if d.get('score',0)>0: add(d.get('suggested'),min(4,d['score']),'Existing topical evidence')
    ranks=d.get('shadow',{}).get('semantic',[])
    if len(ranks)>=2 and ranks[0][1]>=.85 and ranks[0][1]-ranks[1][1]>=.20: add(ranks[0][0],2,'Experimental semantic suggestion')
    ranked=sorted(scores,key=lambda k:(-scores[k],k)); top=ranked[0] if ranked else None
    if d.get('category') not in (None,'Needs review'):
        top=d['category']; tier='accepted'
    elif top and scores[top]>=3 and (len(ranked)==1 or scores[top]>scores[ranked[1]]):
        tier='provisional' if scores[top]>=6 and m.get('body_status')=='full' else 'weak suggestion'
    else: top=None; tier='unresolved'
    return {'topic':top,'tier':tier,'candidates':[{'topic':k,'evidence_score':scores[k],'signals':reasons[k]} for k in ranked[:5]],'policy':'routing only; scores not calibrated; review and risk unchanged'}
