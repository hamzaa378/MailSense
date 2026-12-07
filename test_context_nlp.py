import unittest
from context_nlp import analyze
from inbox_filters import matches

def a(subject,body,category='Other',risk=(),**kwargs):
    return analyze(dict(subject=subject,body=body,body_status='full')|kwargs,dict(category=category,suggested=category,risk_evidence=list(risk)))
class ContextTests(unittest.TestCase):
    def test_deadline(self): self.assertEqual(a('Assignment','Please submit by tomorrow. Deadline is tomorrow.')['priority'],'High')
    def test_action(self): self.assertEqual(a('Project','Please review the document.')['priority'],'Important')
    def test_negation(self): self.assertEqual(a('Update','No action required. Do not reply.')['priority'],'Normal')
    def test_promo(self): self.assertEqual(a('Sale','Please complete your purchase. Offer expires today.','Promotions')['priority'],'Low / informational')
    def test_security(self): self.assertEqual(a('Security alert','New device signed in.')['priority'],'High')
    def test_missing(self): self.assertEqual(a('Urgent','Please reply.',body_status='partial')['priority'],'Unknown')
    def test_reply_to(self): self.assertEqual(a('Welcome','Get started.',risk=['Reply-To domain differs from sender (may be legitimate)'])['scam_tier'],'Caution / verify')
    def test_otp(self): self.assertEqual(a('Verification code','Never share your verification code.')['scam_tier'],'No strong indicators')
    def test_scam(self): self.assertEqual(a('Account will be suspended','Please send your password immediately.')['scam_tier'],'Possible phishing / scam')
    def test_legitimate_threat_only(self): self.assertEqual(a('Account will be suspended','Please review your account settings.')['scam_tier'],'Caution / verify')
    def test_educational(self): self.assertEqual(a('Security training','Scammers may ask you to share your password.')['scam_tier'],'No strong indicators')
    def test_filter(self):
        d={'category':'Other','context_nlp':a('Request','Please reply.')}; r={'correction':None,'provider':'Gmail'}; self.assertTrue(matches(r,{},d,status='Context important')); self.assertFalse(matches(r,{},d,status='Possible phishing / scam'))
    def test_semantic_advisory(self):
        class Fake:
            def predict_descriptions(self,*args): return [('Time sensitive',.99)]
        d=analyze({'subject':'Hi','body':'Good morning','body_status':'full'},{},Fake());self.assertEqual(d['priority'],'Normal');self.assertEqual(d['semantic_context'],[('Time sensitive',.99)])
if __name__=='__main__':unittest.main()
