"""Conservative priority review evidence; never schedules or declares a message safe."""
import re
from email.utils import parseaddr
from urllib.parse import urlsplit
from text_processing import topical_body,normalized_subject
from context_v013 import extract
from security import domain,indicators
ACT=re.compile(r'\b(?:submit|respond|reply|approve|confirm|complete|pay|sign|upload|review|register|attend|renew|provide|return|send|file|verify|acknowledge|contact|reschedule)\b',re.I)
DUE=re.compile(r'\b(?:by|before|due|deadline|no later than|within|expires?)\b.{0,65}\b(?:today|tonight|tomorrow|midnight|noon|\d{1,4}|monday|tuesday|wednesday|thursday|friday|saturday|sunday|end of (?:day|business))\b',re.I)
OBL=re.compile(r'\b(?:action required|response required|required to|must|need to|please|kindly|outstanding (?:balance|payment)|payment due|submission due|deadline|mandatory)\b',re.I)
NEG=re.compile(r"\b(?:no action (?:is )?required|no (?:need|obligation) to|not required|do not|don.t|must not|need not|optional|for (?:your )?information only|example|simulation|training exercise)\b",re.I)
MARKETING=re.compile(r'\b(?:sale|discount|coupon|special offer|shop now|limited.time offer|clearance|unsubscribe|promotional)\b',re.I)

def priority_review(subject,body,complete=True):
    if not complete:return {'priority_review':False,'status':'incomplete','evidence':[]}
    text=normalized_subject(subject)+'\n'+topical_body(body);hits=[];promo=bool(MARKETING.search(text));old=extract(subject,body)
    for clause in re.split(r'\n+|(?<=[.!?;])\s+|\bbut\b',text,flags=re.I):
        if NEG.search(clause) or not DUE.search(clause):continue
        if OBL.search(clause) and (ACT.search(clause) or re.search(r'\b(?:payment|invoice|assignment|application|report|balance|submission)\b',clause,re.I)):
            if promo and not re.search(r'\b(?:invoice|outstanding balance|assignment|mandatory|payment due)\b',clause,re.I):continue
            hits.append('explicit_action_and_deadline')
    if old['priority']=='High' and not promo:hits.append('existing_deadline_extractor')
    return {'priority_review':bool(hits),'status':'advisory_only','evidence':sorted(set(hits)),'promotion_cue':promo,'context':old}

def security_review(subject,body,sender='',reply_to='',auth=None,provider_verified=False):
    """Only provider-verified authentication evidence; message-supplied headers never trusted."""
    result=indicators(subject,body,sender);sd=domain(sender);rd=domain(reply_to)
    if sd and rd and sd!=rd:result.append('Reply-To differs from From domain; verify correspondence')
    text=(subject+'\n'+topical_body(body))[:20000]
    if re.search(r'\b(?:changed|new|updated)\s+(?:bank|payment|account)\s+(?:details|instructions|number)\b',text,re.I):result.append('Payment instruction change; confirm using known contact')
    if re.search(r'\b(?:password|verification code|one.time code|otp)\b',text,re.I) and re.search(r'\b(?:send|share|reply|provide|confirm)\b',text,re.I):result.append('Possible request for authentication secret; verify intent')
    for key in ('spf','dkim','dmarc'):
        if provider_verified and isinstance(auth,dict) and str(auth.get(key,'')).lower() in ('fail','softfail','permerror'):result.append(key.upper()+' provider-reported failure')
    return {'status':'advisory','indicators':sorted(set(result)),'authentication':'provider_verified_input' if provider_verified else 'unverified_or_unavailable','safe_verdict':False,'network_requests':0}

# New authored diagnostic scenarios; not real email and not statistical validation.
CHALLENGE=[
('Assignment','Please submit the report no later than tomorrow.',1),('Invoice','Payment is due by 17:00 today.',1),('Meeting','Please confirm attendance by noon.',1),('Approval','You must approve the request by Friday.',1),('Registration','Please register before 2027-04-15.',1),('Application','Please upload the form within 2 days.',1),('Review','Please review the draft by end of day.',1),('Required response','Response required by tomorrow. Please reply by tomorrow.',1),('Payment','Please pay the outstanding invoice by Monday.',1),('Reminder','Please submit the form before midnight.',1),('Update','No action required; the deadline is tomorrow.',0),('Sale','Please shop now. Special offer expires tonight.',0),('Training','Simulation: please send the sample by tomorrow.',0),('Newsletter','We publish the report by Friday each week.',0),('Optional','No need to reply by noon.',0),('Routine','Please review the document when convenient.',0),('Confirmation','Your payment was received yesterday.',0),('Greeting','Hope your week goes well.',0),('Sale reminder','Coupon expires tomorrow; shop now.',0),('Quote','Thanks for the update.\nOn Monday wrote:\nPlease approve by tomorrow.',0),('FYI','For information only: deadline is Friday.',0),('Cancellation','You do not need to register before Friday.',0),('Status','The meeting is scheduled for next week.',0),('Renewal','Please renew your permit by 2027-05-01.',1)]

def challenge_report():
    from sklearn.metrics import precision_score,recall_score,f1_score,confusion_matrix
    y=[x[2] for x in CHALLENGE];out={}
    for name,p in [('v013',[extract(s,b)['priority']=='High' for s,b,_ in CHALLENGE]),('v014',[priority_review(s,b)['priority_review'] for s,b,_ in CHALLENGE])]:
        out[name]={'precision':float(precision_score(y,p,zero_division=0)),'recall':float(recall_score(y,p,zero_division=0)),'f1':float(f1_score(y,p,zero_division=0)),'confusion':confusion_matrix(y,p,labels=[0,1]).tolist()}
    return {'rows':len(y),'metrics':out,'note':'Authored rule-development scenarios, not independent or real-mail accuracy; no automatic priority assignment.'}
