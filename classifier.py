"""Conservative offline classifier. Evidence score is NOT a probability."""
from dataclasses import dataclass, asdict
import re
from text_processing import html_text, clean_body, topical_body, normalized_subject, normalize
from email.utils import parseaddr

CATEGORIES = {
 'Academic': [r'\b(?:assignment|coursework|exam(?:ination)?|semester|lecture|university|campus|student portal|grades?)\b',r'\b(?:submission deadline|course registration|class schedule|academic transcript|tuition fee)\b'],
 'Work': [r'\b(?:project update|team meeting|workplace|client deliverable|sprint planning|status report|timesheet)\b',r'\b(?:agenda|milestone|deliverables?|action items|project team|meeting minutes)\b'],
 'Finance': [r'\b(?:bank statement|credit card statement|account statement|payment due|invoice|tax return|transaction alert)\b',r'\b(?:amount due|billing period|balance due|debited|credited|payment received|account balance|payment confirmation)\b'],
 'Shopping': [r'\b(?:order confirmation|your order|shipment|shipped|delivery update|tracking number|package delivery)\b',r'\b(?:order number|estimated delivery|out for delivery|delivery address|order total|tracking id|return requested)\b'],
 'Promotions': [r'\b(?:limited time offer|exclusive offer|flash sale|discount code|special offer|clearance sale)\b',r'\b(?:shop now|percent off|promo code|save up to|sale ends|coupon|% off)\b'],
 'Travel': [r'\b(?:flight confirmation|flight booking|hotel reservation|boarding pass|travel itinerary|booking confirmation)\b',r'\b(?:flight number|departure|arrival|check-in|check in|reservation number|boarding gate|check-out)\b'],
 'Job and career': [r'\b(?:job application|job interview|interview invitation|recruitment|job offer|career opportunity|interview scheduled)\b',r'\b(?:hiring manager|recruiter|candidate|position applied|interview panel|confirm attendance|job description)\b'],
 'Security': [r'\b(?:verification code|one.time password|sign.in alert|password reset|security alert|new login|two.factor authentication)\b',r'\b(?:do not share|expires in|new device|account activity|reset your password|login attempt|verification request)\b'],
 'Newsletter': [r'\b(?:weekly digest|monthly newsletter|daily briefing|weekly roundup|newsletter|subscriber update)\b',r'\b(?:unsubscribe|view in browser|manage preferences|this week.s edition|top stories)\b'],
 'Personal': [r'\b(?:birthday party|family gathering|dinner invitation|wedding invitation|personal invitation)\b',r'\b(?:see you soon|rsvp|love you|bring your family|celebrate with us)\b'],
}
@dataclass
class Decision:
    category: str
    suggested: str
    status: str
    score: int
    margin: int
    alternatives: list
    priority: str
    risk: str
    evidence: list
    risk_evidence: list
    review_reasons: list
    secondary_categories: list
    action: str
    engine: str = 'rules-v0.3'

def classify(subject='',body='',sender='',headers=None):
    raw_subject=normalize((subject or '')[:500]); subject=normalized_subject(subject).lower()
    original_body=clean_body(body).lower(); body=topical_body(body).lower()
    headers={str(k).lower():str(v) for k,v in (headers or {}).items()}
    scores={}; explanations={}; support={}
    for cat,(first,second) in CATEGORIES.items():
        # Newsletter footer is weak context only, and never a primary trigger.
        src=original_body if cat=='Newsletter' else body
        sm=set(re.findall(first,subject,re.I)); bm=set(re.findall(first,src,re.I))
        sx=set(re.findall(second,subject,re.I)); bx=set(re.findall(second,src,re.I))
        # Repeated matches across subject/body do not count as independent evidence.
        score=3*bool(sm)+2*bool(bm-sm)+2*bool(sx)+2*bool(bx-sx)
        scores[cat]=score
        support[cat]=bool(sm or bm) and bool((sx|bx)-(sm|bm))
        explanations[cat]=[f'{source}: {term}' for source,terms in [('subject',sm|sx),('body',bm|bx)] for term in sorted(terms)][:8]
    ranked=sorted(scores,key=lambda c:(-scores[c],c)); top=ranked[0]; best=scores[top]; margin=best-scores[ranked[1]]
    reasons=[]
    if best<5: reasons.append('Insufficient topical evidence')
    if margin<3: reasons.append('Competing categories or weak separation')
    if not support[top]: reasons.append('No independent corroborating evidence')
    # A genuinely substantial competing topic should be reviewed, even if the winner is stronger.
    secondary=[c for c in ranked[1:] if scores[c]>=4 and support[c]]
    if secondary: reasons.append('Multiple substantial topics')
    # Reply/forward subject often describes earlier content, not the current request.
    if raw_subject.strip().lower()!=subject and re.match(r'^\s*(?:re|fw|fwd|aw|wg)\s*:',raw_subject,re.I):
        if not support[top] or not re.search(CATEGORIES[top][0],body,re.I): reasons.append('Reply/forward topic not corroborated in current body')
    text=subject+'\n'+original_body
    risk=[]
    for pat,label in [(r'\b(?:send|reply with|provide|share)\s+(?:your\s+)?(?:password|otp|verification code|pin)\b','Requests a credential or verification code'),(r'\b(?:gift cards?|crypto(?:currency)?|bitcoin)\b.{0,65}\b(?:pay|payment|transfer|send)\b|\b(?:pay|payment|transfer|send)\b.{0,65}\b(?:gift cards?|crypto(?:currency)?|bitcoin)\b','Unusual payment request'),(r'\b(?:account (?:will be|has been) (?:suspended|closed)|immediate verification required)\b','Account threat or pressure')]:
        # Do not treat explicitly negated credential requests as direct requests.
        for match in re.finditer(pat,text,re.I):
            prefix=text[max(0,match.start()-45):match.start()]
            if label.startswith('Requests') and re.search(r"(?:never|do not|don't|not|will not|won't)\s+(?:ever\s+)?$",prefix): continue
            risk.append(label); break
    if re.search(r'\bdmarc\s*=\s*fail\b',headers.get('authentication-results',''),re.I): risk.append('Reported DMARC failure (unverified header)')
    def domain(value):
        address=parseaddr(value)[1]; return address.rsplit('@',1)[-1].lower() if '@' in address else ''
    from_domain=domain(sender); reply_domain=domain(headers.get('reply-to',''))
    if from_domain and reply_domain and from_domain!=reply_domain: risk.append('Reply-To domain differs from sender (may be legitimate)')
    from security import indicators
    risk=list(dict.fromkeys(risk+indicators(raw_subject,original_body,sender,headers)))
    if risk: reasons.append('Risk indicators require review')
    # Missing content cannot validate a topical assignment.
    if not (original_body if top=='Newsletter' else body).strip(): reasons.append('No current message body available')
    accepted=not reasons
    suggested=top if best else 'Other'
    priority='Review for urgency' if re.search(r'\b(?:action required|deadline|due today|urgent|confirm attendance|expires today|respond by)\b',text) and not (suggested in ('Promotions','Newsletter') and accepted) else 'Normal / unspecified'
    action='Review request' if re.search(r'\b(?:please (?:reply|confirm|submit|respond|review)|action required|respond by|confirm attendance)\b',text) else 'No explicit request detected'
    return Decision(top if accepted else 'Needs review',suggested,'accepted' if accepted else 'needs review',best,margin,[(c,scores[c]) for c in ranked if scores[c]>0][:3],priority,'Review risk indicators' if risk else 'No obvious indicators detected',explanations[top] if best else [],risk,reasons,secondary,action)
