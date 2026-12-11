"""English advisory extraction. No scheduling or mailbox mutation."""
import re,datetime as dt
from text_processing import topical_body,normalized_subject
REQUEST=re.compile(r'\b(?:please\s+(?:kindly\s+)?|kindly\s+|you (?:must|need to|are required to)\s+|(?:could|would|can) you\s+)(reply|respond|submit|confirm|review|approve|sign|send|pay|attend|complete|provide|update|return|share|bring|select|upload|register|call|schedule)\b',re.I)
OBLIGATION=re.compile(r'\b(?:payment|invoice|balance|assignment|report|application|submission|registration)\s+(?:is\s+)?due\b|\b(?:interview|appointment|exam)\s+(?:is\s+)?scheduled\b',re.I)
NEG=re.compile(r"\b(?:no action (?:is )?required|no need to|not required|do not|don't|never|must not|need not|for information only|example|simulation|training exercise)\b",re.I)
MONTH=r'(?:January|February|March|April|May|June|July|August|September|October|November|December)'
DATE=re.compile(r'\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+'+MONTH+r'\s+\d{4}|'+MONTH+r'\s+\d{1,2},?\s+\d{4}|today|tomorrow|(?:next\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|within\s+\d{1,3}\s+(?:hours?|days?))\b',re.I)
TIME=re.compile(r'\b(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM))?\b|\b(?:1[0-2]|[1-9])\s*(?:AM|PM)\b',re.I)
DEADLINE=re.compile(r'\b(?:by|before|due(?:\s+on)?|deadline(?:\s+is)?|within|expires(?:\s+on)?|scheduled(?:\s+for)?)\b',re.I)
PROMO=re.compile(r'\b(?:discount|sale|coupon|offer|clearance|save on|promotional|browse our)\b',re.I)

def resolve_date(value,anchor=None):
    v=value.strip();lo=v.casefold()
    for fmt in ('%Y-%m-%d','%d %B %Y','%B %d, %Y','%B %d %Y'):
        try:return dt.datetime.strptime(v,fmt).date().isoformat()
        except ValueError:pass
    if anchor and lo in ('today','tomorrow'):
        return (anchor+dt.timedelta(days=int(lo=='tomorrow'))).isoformat()
    return None # weekdays, hours and ambiguous dates stay unresolved

def extract(subject,body,anchor=None,complete=True):
    if not complete:return {'status':'incomplete','actions':[],'obligations':[],'deadlines':[],'priority':'Unknown','promotion_cue':False,'reminder_candidates':[]}
    text=topical_body(body);s=normalized_subject(subject);actions=[];obligations=[];deadlines=[]
    # Keep ISO dates and time punctuation; split only on sentence boundaries or line breaks.
    for clause in re.split(r'\n+|(?<=[.!?;])\s+',text):
        clause=clause.strip()[:1000]
        if not clause or NEG.search(clause):continue
        a=REQUEST.search(clause);o=OBLIGATION.search(clause)
        if a:actions.append({'verb':a.group(1).lower(),'evidence':clause})
        if o:obligations.append({'evidence':clause})
        if (a or o) and DEADLINE.search(clause):
            for d in DATE.finditer(clause):
                before=clause[max(0,d.start()-70):d.start()]
                if not DEADLINE.search(before) and not d.group().lower().startswith('within'):continue
                time=TIME.search(clause[d.end():d.end()+40]);resolved=resolve_date(d.group(),anchor)
                deadlines.append({'expression':d.group(),'date':resolved,'time_text':time.group() if time else None,'evidence':clause,'status':'date_resolved' if resolved else 'needs_review'})
    promo=bool(PROMO.search(s+' '+text))
    priority='Low / informational' if promo and not obligations else 'High' if deadlines and (actions or obligations) else 'Important' if actions or obligations else 'Normal'
    # Suggestions only, no conversion to timezone or calendar action.
    reminders=[{'date':d['date'],'time_text':d['time_text'],'evidence':d['evidence'],'status':'advisory; confirm timezone and obligation'} for d in deadlines if d['date'] and not promo]
    return {'status':'advisory','actions':actions,'obligations':obligations,'deadlines':deadlines,'priority':priority,'promotion_cue':promo,'reminder_candidates':reminders}
