"""Additional full-body signatures; no Gmail label or model-score promotion."""
import re
from text_processing import normalized_subject, topical_body, normalize
from gmail_intelligence import enhance

EXTRA=(
 ('Security','Verification',r'\b(?:verify (?:your )?email|confirm (?:your )?email|email verification)\b',r'\b(?:use (?:the |this |your )?(?:verification |confirmation )?code|enter (?:the |this |your )?(?:verification |confirmation )?code|code (?:will )?expir(?:es|e)|confirm .{0,30}(?:email|address)|verify .{0,30}(?:email|address))\b'),
 ('Promotions','Offer',r'\b(?:shop .{0,45}offers?|festive offers?|exclusive offers?)\b',r'\b(?:shop today|explore (?:our |the )?(?:offers|collection)|offers? .{0,35}(?:valid|ends|available)|special prices|terms and conditions)\b'),
 ('Travel','Ticket',r'\bticket\b',r'\b(?:passenger|pnr|flight number|departure|boarding gate|airline|train number|booking reference)\b'),
)

def enhance_v07(m,d):
    d=enhance(m,d)
    if d['status']=='accepted' or m.get('body_status')!='full' or d['risk_evidence']: return d
    if set(d.get('review_reasons',[]))-{'Insufficient topical evidence','Competing categories or weak separation','No independent corroborating evidence'}: return d
    raw=normalize(m.get('subject','')); subject=normalized_subject(raw).casefold()
    if re.match(r'^\s*(?:re|fw|fwd|aw|wg)\s*:',raw,re.I): return d
    body='\n'.join(x for x in topical_body(m.get('body','')).casefold().splitlines() if x.strip()!=subject)
    if not body.strip(): return d
    found=[]
    for cat,sub,sp,bp in EXTRA:
        a=re.search(sp,subject);b=re.search(bp,body)
        if a and b and a.group()!=b.group(): found.append((cat,sub))
    cats={c for c,s in found}
    if len(cats)!=1: return d
    cat=next(iter(cats)); prior=set(d.get('gmail_intelligence',{}).get('intent_candidates',[]))
    if prior-{cat} or set(d.get('secondary_categories',[]))-{cat} or (d['score']>=4 and d['suggested']!=cat): return d
    d['gmail_intelligence']['v07_resolved_reasons']=d['review_reasons'][:]
    d.update(category=cat,suggested=cat,status='accepted',engine='gmail-intent-v0.7',review_reasons=[],intent_subcategories=sorted({s for c,s in found}))
    d['evidence']=d['evidence']+['v0.7 independent subject and body intent cues']
    return d
