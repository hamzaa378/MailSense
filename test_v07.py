import unittest,json
from test_v04 import message,row
from decision_pipeline import decide
from integrated import combined
from inbox_filters import matches
from quality_audit import audit

FIXTURES=[
 ('Verify your email','Use your confirmation code to activate the profile.','Security','Security'),
 ('Shop festive offers','Explore our collection.','Promotions','Promotions'),
 ('Your ticket','Passenger details enclosed.','Travel','Travel'),
 ('Welcome to the service','Get started with your account.','Needs review','Account onboarding'),
 ('How does the process work?','Read the answer in the discussion.','Needs review','Content and discussions'),
 ('Happy National Day','Wishing you joy and happiness.','Needs review','Greetings'),
 ('यह कैसे काम करता है','पूरा पढ़ें और जवाब देखें।','Needs review','Content and discussions'),
 ('सत्यापन कोड','कोड दर्ज करें','Needs review','Security'),
 ('Special offer','Please send your password immediately.','Needs review','Promotions'),
 ('Your ticket','Please call when free.','Needs review','Travel'),
 ('Hello','Good morning.','Needs review',None),
 ('Re: Verify your email','Use your confirmation code.','Needs review','Security'),
]

def msg(s,b,**extra):return dict(message(subject=s,body=b),body_status='full',**extra)
class V07Tests(unittest.TestCase):
    def test_fixtures(self):
        for s,b,cat,topic in FIXTURES:
            with self.subTest(s=s):
                d=decide(msg(s,b));self.assertEqual(d['category'],cat);self.assertEqual(d['routing']['topic'],topic)
    def test_partial(self):
        m=msg('Your ticket','Passenger details enclosed.');m['body_status']='partial';d=decide(m);self.assertEqual(d['category'],'Needs review');self.assertEqual(d['routing']['tier'],'weak suggestion')
    def test_echo(self): self.assertEqual(decide(msg('Your ticket','Your ticket'))['category'],'Needs review')
    def test_risk(self):
        d=decide(msg('Your ticket','Passenger details. Please send your password.'));self.assertTrue(d['risk_evidence']);self.assertEqual(d['category'],'Needs review')
    def test_conflict(self): self.assertEqual(decide(msg('Your ticket and verify your email','Passenger details. Use your confirmation code.'))['category'],'Needs review')
    def test_header_no_authority(self): self.assertIsNone(decide(msg('Hello','Good morning',gmail_labels=['CATEGORY_PROMOTIONS']))['routing']['topic'])
    def test_manual_override_filter(self):
        m=msg('Welcome to the service','Get started with your account.');d=decide(m);r={'provider':'Gmail','correction':'Work'};self.assertTrue(matches(r,m,d,topic='Work'));self.assertFalse(matches(r,m,d,topic='Account onboarding'))
    def test_routed_filter(self):
        m=msg('Welcome to the service','Get started with your account.');d=decide(m);r={'provider':'Gmail','correction':None};self.assertTrue(matches(r,m,d,status='Routed for review',topic='Account onboarding'));self.assertFalse(matches(r,m,d,status='Automatically categorized'))
    def test_unresolved_filter(self):
        m=msg('Hello','Good morning.');d=decide(m);self.assertTrue(matches({'provider':'Gmail','correction':None},m,d,status='Unresolved topic',topic='Unresolved'))
    def test_semantic_veto_stays(self):
        class Sem:
            def predict(self,*args): return [('Finance',.99),('Travel',.02)]
        d=combined(msg('Your ticket','Passenger details enclosed.'),{},Sem());self.assertEqual(d['category'],'Needs review');self.assertNotEqual(d['routing']['tier'],'accepted')
    def test_audit_aggregate(self):
        m=msg('Welcome to the service','Get started with your account.');r=row(m,label=None);r['decision']=json.dumps(decide(m));a=audit([r]);self.assertEqual(a['pending_review_routing_tiers']['provisional'],1);self.assertNotIn(m['subject'],json.dumps(a))
    def test_legacy_comparison(self):
        m=msg('Your ticket','Passenger details enclosed.');self.assertEqual(decide(m,legacy=True)['category'],'Needs review');self.assertEqual(decide(m)['category'],'Travel')
