"""Independent local filters. Unknown provider metadata never means read or unstarred."""
import json
from personalization import review_priority

def matches(row,m,d,provider='All',category='All',status='All',mailbox='All',query='',suggestion='All',topic='All'):
    cat=row['correction'] or d['category']; risk=bool(d.get('risk_evidence')); reviewed=bool(row['correction'])
    if provider!='All' and row['provider']!=provider: return False
    if category!='All' and cat!=category: return False
    if suggestion!='All' and d.get('suggested')!=suggestion and suggestion not in d.get('topic_suggestions',[]): return False
    routing=d.get('routing',{})
    routed= row['correction'] or routing.get('topic') or (cat if cat!='Needs review' else 'Unresolved')
    if topic!='All' and routed!=topic: return False
    if status=='Unresolved topic' and (reviewed or routed!='Unresolved'): return False
    if status=='Routed for review' and (reviewed or cat!='Needs review' or routed=='Unresolved'): return False
    if status=='Needs review' and (reviewed or cat!='Needs review'): return False
    if status=='Risk indicators' and not risk: return False
    if status=='Review queue' and not (risk or (not reviewed and cat=='Needs review')): return False
    if status=='Manually reviewed' and not reviewed: return False
    if status=='Automatically categorized' and (reviewed or cat=='Needs review'): return False
    if status=='Incomplete body' and m.get('body_status') not in ('snippet','missing','partial','legacy_unknown',None): return False
    if status=='Not attachment-scanned' and d.get('mailguard',{}).get('status','not_requested')!='not_requested': return False
    context=d.get('context_nlp',{})
    if status=='Context important' and context.get('priority') not in ('High','Important'): return False
    if status=='Possible phishing / scam' and context.get('scam_tier')!='Possible phishing / scam': return False
    if status=='Security caution' and context.get('scam_tier')!='Caution / verify': return False
    if status=='Attachment warning' and context.get('scam_tier')!='Attachment warning': return False
    labels=m.get('gmail_labels')
    if mailbox in ('Unread','Starred','Important') and (not isinstance(labels,list) or {'Unread':'UNREAD','Starred':'STARRED','Important':'IMPORTANT'}[mailbox] not in labels): return False
    if mailbox=='Has attachments' and not m.get('attachment_count',0): return False
    corpus=' '.join([*(str(m.get(k,'')) for k in ('subject','sender','body','account')),cat,str(d.get('suggested','')),str(d.get('subcategory_suggestions',[])),routed]).casefold()
    return all(term in corpus for term in query.casefold().split())
