"""Local contextual priority and scam triage. No network, no safety guarantees.
Legacy risk evidence is retained; a weak observation is not a phishing flag.
"""
import re, math
from text_processing import normalize, topical_body

DESCRIPTIONS = {
    'Action required':'a message requesting the recipient to perform a concrete task or respond to a specific request',
    'Time sensitive':'a real deadline, appointment, urgent account event or obligation requiring the recipient to act soon',
    'Informational':'an informational message, newsletter, greeting or advertisement without a personal obligation',
}

def clauses(text):
    return [x.strip() for x in re.split(r'[\n.!?;]+',normalize(text)[:18000].casefold()) if x.strip()]

def matches(parts,pattern):
    # Reject locally negated, quoted/illustrative, and warning-only matches.
    for part in parts:
        if re.search(r'\b(?:example|simulation|training exercise|how to spot|tips to avoid|scammers may|scammers might)\b',part): continue
        for hit in re.finditer(pattern,part):
            before=part[max(0,hit.start()-65):hit.start()]
            if re.search(r"\b(?:never|do not|don't|not required to|no need to|will not|won't|must not)\s+(?:ever\s+)?(?:please\s+)?$",before): continue
            if re.search(r'\b(?:no action required|no action is required|for information only)\b',part): continue
            return True
    return False

def analyze(m,d,semantic=None):
    s=normalize(m.get('subject',''))[:500]; body=topical_body(m.get('body','')); parts=clauses(body); subject_parts=clauses(s)
    labels=m.get('gmail_labels') or []; cat=d.get('category'); candidate=d.get('suggested'); evidence=[]
    promotional=(cat in ('Promotions','Newsletter','Greetings','Content and discussions') or candidate in ('Promotions','Newsletter','Greetings','Content and discussions') or 'CATEGORY_PROMOTIONS' in labels)
    action=matches(parts,r'\b(?:please\s+(?:reply|respond|confirm|submit|review|complete|attend|pay|approve|sign|send)|(?:reply|respond|submit|confirm|pay|complete|approve|sign)\s+(?:by|before|within)|(?:you must|you need to)\s+(?:reply|submit|confirm|pay|complete|attend|respond))\b|(?:कृपया|जमा करें|उत्तर दें)')
    deadline=matches(parts,r'\b(?:due (?:today|tomorrow|on|by)|deadline|respond by|submit by|before \d|within \d+ (?:hours?|days?)|expires (?:today|tomorrow)|by (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b|(?:अंतिम तिथि|आज तक|कल तक)')
    security_event=matches(subject_parts,r'\b(?:security alert|new sign.in|unusual activity|password changed|new login)\b') and matches(parts,r'\b(?:new device|new sign.in|signed in|login attempt|account activity|password (?:was |has been )?changed)\b')
    obligation=matches(parts,r'\b(?:amount due|balance due|payment due|appointment scheduled|interview scheduled|exam timetable|submission deadline|flight departure)\b')
    if action: evidence.append('Current body contains a concrete request')
    if deadline: evidence.append('Current body contains a deadline or time constraint')
    if security_event: evidence.append('Account event corroborated by subject and body')
    if obligation: evidence.append('Possible personal obligation or appointment')
    scores=[]; sem_status='not requested'
    if semantic:
        try:
            scores=[(c,float(p)) for c,p in semantic.predict_descriptions(s,body,DESCRIPTIONS) if math.isfinite(float(p))]; sem_status='advisory; uncalibrated'
        except Exception: sem_status='inference failed; contextual rules retained'
    priority='Normal'; action_status='No concrete request detected'
    if m.get('body_status')!='full' or not body.strip(): priority='Unknown'; action_status='Incomplete body'
    elif promotional and not security_event: priority='Low / informational'; action_status='Promotional or informational request' if action else action_status
    elif security_event or ((action or obligation) and deadline): priority='High'; action_status='Review account activity' if security_event else 'Time-sensitive obligation or request'
    elif action or obligation: priority='Important'; action_status='Review requested action' if action else 'Review obligation'
    if 'IMPORTANT' in labels: evidence.append('Gmail marked important (context only)')
    # Separate scam families; multiple weak signals are not a high-risk flag.
    legacy=[str(x) for x in d.get('risk_evidence',[])]; families={}; weak=[]
    patterns={'credential request':r'\b(?:send|reply with|provide|share|tell us)\s+(?:your\s+|the\s+)?(?:password|otp|verification code|pin|one.time code)\b', 'unusual payment request':r'\b(?:pay|send|transfer|purchase|buy)\b.{0,50}\b(?:gift cards?|bitcoin|cryptocurrency)\b', 'coercive pressure':r'\b(?:account (?:will be|has been) (?:suspended|closed)|immediate verification required|act now or|final warning)\b', 'sensitive link request':r'\b(?:click|follow|open)\b.{0,80}\b(?:verify|reset|sign in|login|password|payment|credentials)\b'}
    for name,p in patterns.items():
        if matches(parts+subject_parts,p): families[name]='Contextual text signal'
    for x in legacy:
        q=x.casefold()
        if 'sender resembles' in q or 'url contains user information' in q: families['deceptive identity or link']='Legacy structural indicator'
        elif 'dmarc failure' in q: families['reported authentication failure']='Unverified header observation'
        elif 'active or embedded content scheme' in q: families['active link']='HTML structural indicator'
        else: weak.append(x)
    guard=d.get('mailguard') or {}; rejected=guard.get('status')=='complete' and guard.get('verdict')=='reject'
    strong={'credential request','unusual payment request','deceptive identity or link','active link'} & families.keys()
    corroborators={'coercive pressure','sensitive link request','deceptive identity or link','active link'} & families.keys()
    high=bool(strong and corroborators and any(a!=b for a in strong for b in corroborators))
    if rejected: tier='Attachment warning'
    elif high: tier='Possible phishing / scam'
    elif families or weak: tier='Caution / verify'
    elif m.get('body_status')!='full': tier='Insufficient evidence'
    else: tier='No strong indicators'
    return {'priority':priority,'action':action_status,'priority_evidence':evidence,'semantic_context':scores,'semantic_status':sem_status,'scam_tier':tier,'scam_families':families,'legacy_observations':legacy,'attachment_scan':guard.get('status','not_requested'),'note':'Experimental triage, not calibrated; no strong indicators does not establish safety.'}
