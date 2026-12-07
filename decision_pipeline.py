from dataclasses import asdict
from classifier import classify
from guard_bridge import apply
from personalization import contextual,enrich

def decide(m,profiles=None,legacy=False):
    d=asdict(classify(m['subject'],m['body'],m['sender'],m.get('headers')))
    if m.get('provider')=='Gmail':
        from gmail_intelligence import enhance
        if legacy: d=enhance(m,d)
        else:
            from intent_v07 import enhance_v07
            d=enhance_v07(m,d)
    d=apply(d,m.get('mailguard'))
    d=enrich(m,d)
    d['subcategory_suggestions']=list(dict.fromkeys(d['subcategory_suggestions']+d.get('intent_subcategories',[])))
    d=contextual(m,d,profiles or {})
    if m.get("provider")=="Gmail" and not legacy:
        from topic_routing import route
        d["routing"]=route(m,d)
    return d
