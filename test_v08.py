import unittest,json
from pilot import classify_pilot,report
from decision_pipeline import decide
from test_v04 import message,row

def m(s,b,**extra):
    return dict(message(subject=s,body=b),**({'body_status':'full'}|extra))
def pred(x): return classify_pilot(x,decide(x))
class PilotTests(unittest.TestCase):
    def test_distribution(self):
        x=m('A long discussion in Hindi','और पढ़ें',sender='Suggested Spaces <digest@example.invalid>',headers={'list-id':'<digest.example.invalid>'});self.assertEqual(pred(x)['category'],'Content and discussions')
    def test_no_sender_only(self):
        x=m('A story','Hello',sender='Suggested Spaces <digest@example.invalid>');self.assertEqual(pred(x)['category'],'Needs review')
    def test_promotions(self):
        x=m('Festive offers','See our collection today',gmail_labels=['CATEGORY_PROMOTIONS']);self.assertEqual(pred(x)['category'],'Promotions')
    def test_verification(self):
        self.assertEqual(pred(m('123456: Verify your email','Use the number shown above.'))['category'],'Security')
    def test_greeting(self): self.assertEqual(pred(m('Happy National Day','Warm wishes to everyone.'))['category'],'Greetings')
    def test_onboarding(self): self.assertEqual(pred(m('Welcome to the platform','Set up your profile.'))['category'],'Account onboarding')
    def test_no_provider_only(self): self.assertEqual(pred(m('Hello','Good morning',gmail_labels=['CATEGORY_PROMOTIONS']))['category'],'Needs review')
    def test_risk(self): self.assertEqual(pred(m('123456: Verify your email','Please send your password.'))['category'],'Needs review')
    def test_incomplete(self): self.assertEqual(pred(m('Festive offers','Shop our collection',body_status='partial',gmail_labels=['CATEGORY_PROMOTIONS']))['category'],'Needs review')
    def test_reply(self): self.assertEqual(pred(m('Re: Welcome to the platform','Set up your profile.'))['category'],'Needs review')
    def test_conflict(self): self.assertEqual(pred(m('Welcome to the platform and festive offers','Set up your profile. Shop our collection.'))['category'],'Needs review')
    def test_preserve_original(self):
        x=m('Order confirmation','Order number 123. Estimated delivery tomorrow.'); self.assertEqual(pred(x)['category'],'Shopping')
    def test_semantic_only_not_authority(self):
        x=m("Welcome to the service","Hello there.");d=classify_pilot(x,decide(x),[("Account onboarding",.99),("Work",.01)]);self.assertEqual(d["category"],"Needs review")
    def test_report_frozen(self):
        x=m('Welcome to the platform','Set up your profile.'); d=pred(x);d['pilot']['initial']={'baseline':'Needs review','decision':'Account onboarding'};r=row(x,label='Account onboarding');r['decision']=json.dumps(d);a=report([r]);self.assertEqual(a['pilot_on_confirmed']['accepted_precision'],1);self.assertEqual(a['baseline_on_confirmed']['abstained'],1);self.assertNotIn(x['subject'],json.dumps(a))
if __name__=='__main__':unittest.main()
