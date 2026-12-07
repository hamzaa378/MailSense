import unittest,json,os,tempfile,sqlite3
from email.message import EmailMessage
from unittest.mock import patch
from dataclasses import asdict
from classifier import classify
from decision_pipeline import decide
from guard_bridge import scan,apply,MAX_RAW
from personalization import profile,contextual,review_priority
from html_security import indicators

def message(i='current',account='a',sender='orders@example.invalid',thread='t0',subject='Order confirmation',body='Order number 124. Estimated delivery tomorrow.'):
    return dict(provider='Gmail',account=account,id=i,sender=sender,thread=thread,subject=subject,body=body,headers={},date='')
def row(m,label='Finance',risk=False):
    return dict(provider=m['provider'],account=m['account'],id=m['id'],correction=label,data=json.dumps(m),decision=json.dumps({'risk_evidence':['risk'] if risk else []}))
def mime(name=None,blob=b'hello'):
    m=EmailMessage();m['From']='sample@example.invalid';m['To']='reader@example.invalid';m.set_content('Synthetic example.')
    if name: m.add_attachment(blob,maintype='application',subtype='octet-stream',filename=name)
    return m.as_bytes()

class IntegrationTests(unittest.TestCase):
    def test_actual_mime_worker(self):
        result=scan(mime('notes.txt')); self.assertIn(result['status'],('complete','partial'));self.assertGreater(result['parts'],0)
        if result['status']=='partial': self.assertIsNone(result['verdict'])
    def test_actual_disguised_attachment(self):
        result=scan(mime('invoice.pdf.exe'));self.assertIn('Potentially executable attachment extension',result['reasons']);self.assertEqual(decide(dict(message(),mailguard=result))['category'],'Needs review')
    def test_magic_bytes(self):
        result=scan(mime('notes.txt',b'MZsynthetic'));self.assertIn('Potential executable or script content',result['reasons'])
    def test_scan_bound(self): self.assertEqual(scan(b'x'*(MAX_RAW+1))['status'],'incomplete')
    def test_timeout(self):
        import subprocess
        with patch('guard_bridge.subprocess.run',side_effect=subprocess.TimeoutExpired('x',1)): self.assertEqual(scan(b'x')['status'],'incomplete')
    def test_reject_is_local_review(self):
        d=decide(dict(message(),mailguard={'status':'complete','verdict':'reject','reasons':[]}));self.assertEqual(d['category'],'Needs review');self.assertTrue(d['risk_evidence'])
    def test_allow_not_override_existing_risk(self):
        m=message(subject='Security alert',body='Please send your password');m['mailguard']={'status':'complete','verdict':'allow','reasons':[]};self.assertEqual(decide(m)['category'],'Needs review')
    def test_no_scan_explicit(self): self.assertEqual(decide(message())['mailguard']['status'],'not_requested')
    def test_link_mismatch(self): self.assertTrue(indicators('<a href="https://other.invalid/a">https://example.invalid/</a>'))
    def test_link_match(self): self.assertFalse(indicators('<a href="https://example.invalid/a">https://example.invalid/</a>'))
    def test_context_does_not_promote(self):
        m=message(subject='Hello',body='Can we talk later?');p=profile([row(message(str(i),thread=str(i),body=b)) for i,b in enumerate(['Your bank statement balance is available for June','Please review the invoice amount and payment deadline','Tax return documentation for the previous financial year'])]);d=decide(m,p);self.assertEqual(d['category'],'Needs review');self.assertEqual(d['context']['sender_suggestion'],'Finance')
    def test_account_isolation(self):
        p=profile([row(message('1',account='b',thread='t0'))]);d=decide(message(),p);self.assertEqual(d['context']['thread_categories'],[])
    def test_thread_conflict(self):
        p=profile([row(message('1',thread='t0'))]);self.assertEqual(decide(message(),p)['category'],'Needs review')
    def test_duplicate_not_independent(self):
        p=profile([row(message(str(i),thread=str(i))) for i in range(4)]);self.assertEqual(decide(message(),p)['context']['sender_reviewed_distinct'],1)
    def test_risky_reviews_excluded(self):
        p=profile([row(message('1'),risk=True)]);self.assertEqual(decide(message(),p)['context']['sender_reviewed_distinct'],0)
    def test_subcategory(self): self.assertIn('Order',decide(message())['subcategory_suggestions'])
    def test_review_queue_risk_priority(self): self.assertGreater(review_priority({'risk_evidence':['x'],'status':'needs review'}),review_priority({'status':'needs review'}))
    def test_persistence_and_rescan(self):
        import app
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp, patch.object(app,'DATA',Path(tmp)), patch.dict(os.environ,{'MAILSENSE_TEST_PASSPHRASE':'synthetic-test-only-password'}):
            m=dict(message(),mailguard={'status':'complete','verdict':'reject','reasons':[]});app.store([m]);
            with app.connect() as db: db.execute('UPDATE messages SET correction=?',('Shopping',))
            app.reclassify()
            with app.connect() as db:
                r=db.execute('SELECT * FROM messages').fetchone();self.assertEqual(r['correction'],'Shopping');self.assertEqual(json.loads(r['decision'])['mailguard']['verdict'],'reject')
            app.store([message()])
            with app.connect() as db: self.assertEqual(json.loads(db.execute('SELECT decision FROM messages').fetchone()[0])['mailguard']['status'],'incomplete')
if __name__=='__main__': unittest.main()
