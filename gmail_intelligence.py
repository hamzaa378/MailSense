"""Conservative Gmail-specific intent rules. Provider labels never authorize decisions.
The rules are hypotheses, not measured probabilities. Preserve all security vetoes.
"""
import re
from text_processing import normalized_subject, normalize, topical_body

# Each signature requires a subject intent AND a distinct current-body cue.
SIGNATURES = [
 ('Security','Verification',r'\b(?:verify (?:your )?(?:email|account|identity)|email verification|confirm your email|verification code|otp|one.time (?:code|password)|security code)\b',r'\b(?:enter (?:the|this|your) code|code (?:is|expires|below)|valid for|confirm (?:your|this) (?:email|address)|verify (?:your|this) (?:email|address)|did not request|didn.t request|do not share)\b'),
 ('Security','Account alert',r'\b(?:security alert|new sign.in|new login|unusual (?:activity|sign.in)|password (?:changed|reset)|account security)\b',r'\b(?:new (?:device|sign.in|login)|signed in|sign.in attempt|login attempt|password (?:was |has been )?changed|review (?:your |this )?activity|recognize (?:this|the) (?:activity|device)|was this you|secure your account)\b'),
 ('Promotions','Offer',r'\b(?:festive (?:offers?|sale)|shop .{0,35}offers?|exclusive (?:deals?|offers?)|special offers?|sale|discount|limited.time (?:deal|offer))\b',r'\b(?:shop now|buy now|save up to|offer ends|discount|coupon|promo code|sale ends|limited time|terms apply|selected items)\b|\b\d{1,2}\s*%\s*off\b'),
 ('Travel','Booking',r'\b(?:e.ticket|flight ticket|ticket confirmation|flight itinerary|flight reservation|hotel confirmation|boarding pass|flight booking|booking confirmation)\b',r'\b(?:booking reference|pnr|flight number|departure|boarding gate|check.in|check.out|passenger|accommodation)\b'),
 ('Finance','Invoice or payment',r'\b(?:invoice|payment receipt|payment confirmation|payment due|statement|bill due|tax receipt)\b',r'\b(?:amount due|balance due|billing period|account statement|payment received|due date|invoice number|total payable|transaction reference|debited|credited)\b'),
 ('Shopping','Order or delivery',r'\b(?:order confirmed|order confirmation|your order|parcel|shipment|delivery update|package|return confirmation)\b',r'\b(?:tracking (?:number|id)|order (?:number|id|total)|estimated delivery|delivery address|out for delivery|shipped|courier|refund issued)\b'),
 ('Newsletter','Digest',r'\b(?:digest|newsletter|top stories|daily briefing|weekly roundup|recommended (?:stories|reads)|your weekly update)\b',r'\b(?:edition|this week|read more|read the full|top stories|roundup|latest articles|recommended reading)\b'),
 ('Academic','Course notice',r'\b(?:exam(?:ination)?|assignment|course registration|university|semester|lecture|campus)\b',r'\b(?:class schedule|submission deadline|student portal|coursework|academic calendar|exam timetable|semester|lecture hall|registration closes)\b'),
 ('Job and career','Recruitment',r'\b(?:interview|job application|job offer|recruitment|career opportunity|application status)\b',r'\b(?:hiring manager|recruiter|candidate|job description|interview panel|position applied|confirm attendance|interview slot)\b'),
 ('Work','Project communication',r'\b(?:project update|team meeting|project status|meeting invitation|sprint planning)\b',r'\b(?:agenda|action items|deliverables?|meeting minutes|milestone|project team)\b'),
]
HINTS={'CATEGORY_PROMOTIONS':'Promotions','CATEGORY_UPDATES':'Other','CATEGORY_FORUMS':'Newsletter','CATEGORY_SOCIAL':'Personal'}

def enhance(m,d):
    d=dict(d); raw=normalize(m.get('subject','')); subject=normalized_subject(raw).casefold(); body=topical_body(m.get('body','')).casefold()
    # A subject echoed in the body is not a second signal.
    body='\n'.join(line for line in body.splitlines() if line.strip()!=subject)
    headers={str(k).lower():str(v) for k,v in (m.get('headers') or {}).items()}
    labels=m.get('gmail_labels'); labels=labels if isinstance(labels,list) else []
    hints=sorted({HINTS[x] for x in labels if x in HINTS})
    candidates=[]; matches=[]
    for cat,sub,sp,bp in SIGNATURES:
        a=re.search(sp,subject); b=re.search(bp,body)
        if a and b and a.group().casefold()!=b.group().casefold():
            candidates.append(cat); matches.append((cat,sub,a.group(),b.group()))
    categories=set(candidates); suggested=d['suggested']
    d['gmail_intelligence']={'body_status':m.get('body_status','legacy_unknown'),'body_chars':len(body),'provider_hints':hints,'mailing_list':bool(headers.get('list-id')),'intent_candidates':sorted(categories),'policy':'gmail-intent-v0.6; uncalibrated'}
    # HTML link findings are separate from topic decisions, but retain the review veto.
    extra=[str(x) for x in m.get('html_risk',[]) if isinstance(x,str)][:20]
    if extra:
        d['risk_evidence']=list(dict.fromkeys(d['risk_evidence']+extra)); d['risk']='Review risk indicators'; d['category']='Needs review';d['status']='needs review';d['review_reasons']=list(dict.fromkeys(d['review_reasons']+['HTML link indicators require review']))
    if m.get('body_status') in ('snippet','missing','partial'):
        d['category']='Needs review'; d['status']='needs review';d['review_reasons']=list(dict.fromkeys(d['review_reasons']+['Complete current body unavailable']))
        return d
    if len(categories)>1 or (categories and d['status']=='accepted' and suggested not in categories):
        d['category']='Needs review'; d['status']='needs review';d['review_reasons']=list(dict.fromkeys(d['review_reasons']+['Independent intent signatures conflict']))
        return d
    if len(categories)!=1 or d['status']=='accepted': return d
    cat=next(iter(categories)); strong_competitors=set(d.get('secondary_categories',[]))-{cat}
    if d['score']>=4 and suggested!=cat: strong_competitors.add(suggested)
    if strong_competitors or d['risk_evidence'] or not body.strip() or re.match(r'^\s*(?:re|fw|fwd|aw|wg)\s*:',raw,re.I): return d
    # Legacy and full MIME bodies are eligible only with explicit independent evidence.
    # Gmail labels, sender history and transformer scores cannot trigger promotion.
    old=d['review_reasons'][:]; d['suggested']=cat;d['category']=cat;d['status']='accepted';d['engine']='gmail-intent-v0.6';d['review_reasons']=[]
    d['gmail_intelligence']['resolved_rule_reasons']=old
    d['evidence']=list(dict.fromkeys(d['evidence']+[f'Intent subject: {a}; distinct body cue: {b}' for c,s,a,b in matches]))
    d['intent_subcategories']=sorted({s for c,s,a,b in matches})
    return d
