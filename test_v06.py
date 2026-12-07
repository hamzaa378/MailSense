import unittest,base64,json
from dataclasses import asdict
from classifier import classify
from decision_pipeline import decide
from gmail_mime import extract,MAX_PART
from inbox_filters import matches
from test_v04 import message

def part(text,mime='text/plain',charset='utf-8'):
    raw=text.encode(charset);return {'mimeType':mime,'headers':[{'name':'Content-Type','value':mime+'; charset='+charset}],'body':{'data':base64.urlsafe_b64encode(raw).decode(),'size':len(raw)}}

# Synthetic cases, not extracted from the user's account. No real-mail accuracy claims.
CASES=[('Verify your email','Enter the code below to complete registration.','Security'),('Security alert','We detected a sign-in attempt. Was this you?','Security'),('Festive offers','Save 25% off selected items.','Promotions'),('Flight ticket','Passenger details and booking reference are enclosed.','Travel'),('Payment receipt','Your transaction reference is recorded.','Finance'),('Parcel update','Your courier has shipped the package.','Shopping'),('Recommended stories','Read the full edition and latest articles.','Newsletter'),('Interview invitation','Choose an interview slot with the recruiter.','Job and career'),('University notice','The academic calendar is now available.','Academic'),('Meeting invitation','The agenda includes action items.','Work'),('Hello','Can we talk later?','Needs review'),('Verify your email','Please send your password now.','Needs review'),('Flight ticket','Flight ticket','Needs review'),('Festive offers','Your bank statement shows an amount due.','Needs review'),('Invoice and order confirmation','Amount due, order number.','Needs review'),('Re: Verify your email','Enter the code below.','Needs review')]
class V06Tests(unittest.TestCase):
    def test_intents(self):
        for s,b,c in CASES:
            with self.subTest(subject=s): self.assertEqual(decide(message(subject=s,body=b))['category'],c)
    def test_labels_not_authority(self):
        d=decide(dict(message(subject='Hello',body='Good morning'),gmail_labels=['CATEGORY_PROMOTIONS']));self.assertEqual(d['category'],'Needs review');self.assertEqual(d['gmail_intelligence']['provider_hints'],['Promotions'])
    def test_missing_body_gate(self):
        for status in ['partial','snippet','missing']:
            self.assertEqual(decide(dict(message(),body_status=status))['category'],'Needs review')
    def test_html_risk_gate(self): self.assertEqual(decide(dict(message(),html_risk=['Synthetic risk']))['category'],'Needs review')
    def test_context_still_vetoes(self):
        from personalization import profile
        from test_v04 import row
        self.assertEqual(decide(message(subject='Verify your email',body='Enter the code below.'),profile([row(message('prior'),label='Finance')]))['category'],'Needs review')
    def test_charset(self): self.assertEqual(extract(part('Café',charset='iso-8859-1'))['body'],'Café')
    def test_external_inline_text(self):
        p={'mimeType':'text/plain','body':{'attachmentId':'x','size':5}}; self.assertEqual(extract(p,lambda _:part('Hello')['body'])['body'],'Hello')
    def test_no_file_fetch(self):
        p={'mimeType':'text/plain','filename':'notes.txt','body':{'attachmentId':'x','size':5}}
        def fail(_): self.fail('File attachment must not be fetched')
        r=extract(p,fail);self.assertEqual(r['attachment_count'],1);self.assertEqual(r['body_status'],'missing')
    def test_size_limit(self):
        p={'mimeType':'text/plain','body':{'attachmentId':'x','size':MAX_PART+1}}
        self.assertEqual(extract(p,lambda _:self.fail('Oversize part fetched'),snippet='preview')['body_status'],'snippet')
    def test_alternative_and_html_risk(self):
        r=extract({'mimeType':'multipart/alternative','parts':[part('Hello'),part('<a href="https://evil.invalid">https://example.invalid</a>','text/html')]});self.assertEqual(r['body'],'Hello');self.assertTrue(r['html_risk'])
    def test_snippet_fallback(self): self.assertEqual(extract({},snippet='Preview')['body_status'],'snippet')
    def test_malformed(self): self.assertEqual(extract({'mimeType':'text/plain','body':{'data':'***'}})['body_status'],'missing')
    def test_combined_filter(self):
        m=dict(message(),gmail_labels=['UNREAD']);d=decide(m);r={'provider':'Gmail','correction':None}
        self.assertTrue(matches(r,m,d,'Gmail','Shopping','Automatically categorized','Unread','order delivery'))
        self.assertFalse(matches(r,m,d,'Gmail','Finance','Automatically categorized','Unread'))
        self.assertFalse(matches(r,m,d,mailbox='Starred'))
    def test_unknown_labels(self): self.assertFalse(matches({'provider':'Gmail','correction':None},message(),decide(message()),mailbox='Unread'))
    def test_reviewed_risk_filter(self):
        m=message();d=dict(decide(m),risk_evidence=['risk']);r={'provider':'Gmail','correction':'Finance'}
        self.assertTrue(matches(r,m,d,category='Finance',status='Review queue'));self.assertFalse(matches(r,m,d,status='Needs review'))
    def test_suggestion_filter(self):
        m=message(subject='Invoice and order confirmation',body='Amount due, order number.');d=decide(m);self.assertTrue(matches({'provider':'Gmail','correction':None},m,d,category='Needs review',suggestion=d['suggested']))
    def test_quality_audit(self):
        from quality_audit import audit
        from test_v04 import row
        m=message(subject='Verify your email',body='Enter the code below.');r=row(m,label='Security');r['decision']=json.dumps(decide(m));a=audit([r]);self.assertEqual(a['v06_rules_without_sender_history']['accepted_precision'],1);self.assertEqual(a['baseline_rules']['abstained'],1);self.assertNotIn(m['subject'],json.dumps(a))
    def test_risk_excluded_training(self):
        from learning import reviewed
        from test_v04 import row
        self.assertEqual(reviewed([row(message(),risk=True)]),[])
    def test_large_body_partial(self): self.assertEqual(extract(part('a'*16001))['body_status'],'partial')
