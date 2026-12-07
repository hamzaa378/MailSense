import unittest,json,tempfile,csv
from pathlib import Path
import numpy as np
from test_v08 import m
from test_v04 import row
from decision_pipeline import decide
from intelligence_v09 import topic_decision,security_decision,auth_observation,history,evaluate_message,report
from train_v09 import fit,predict_head,security_metrics,choose_threshold,load_public,signature
from topic_policy_v09 import study
from acquire_v09 import verify,digest,MODELS

N=[('Promotions',.99),('Shopping',.05)];E=[('Promotions',.90),('Shopping',.80)]
class V09(unittest.TestCase):
    def test_topic_promotion(self):
        x=m('Festive collection','Browse the collection and offers today.'); b=decide(x); b['category']='Needs review';self.assertEqual(topic_decision(x,b,N,E,{})['category'],'Promotions')
    def test_independent_security(self):
        x=m('Festive offers','Please send your password immediately. Your account will be suspended.');b=decide(x);b['category']='Needs review';d=topic_decision(x,b,N,E,{});self.assertEqual(d['category'],'Promotions');self.assertEqual(security_decision(x,b)['scam_tier'],'Possible phishing / scam')
    def test_partial_corroboration(self):
        x=m('Festive offers','Shop our collection',body_status='partial',gmail_labels=['CATEGORY_PROMOTIONS']);b=decide(x);self.assertEqual(topic_decision(x,b,N,E,{})['category'],'Promotions');self.assertEqual(security_decision(x,b)['scam_tier'],'Insufficient evidence')
    def test_partial_without_evidence(self):
        x=m('Unknown subject','',body_status='missing');b=decide(x);self.assertEqual(topic_decision(x,b,N,E,{})['category'],'Needs review')
    def test_disagreement(self):
        x=m('Festive collection','Browse new collections');b=decide(x);b['category']='Needs review';self.assertEqual(topic_decision(x,b,N,list(reversed([(c,1-s) for c,s in E])),{})['category'],'Needs review')
    def test_near_tie(self):
        x=m('Festive collection','Browse new collections');b=decide(x);b['category']='Needs review';self.assertEqual(topic_decision(x,b,N,[('Promotions',.91),('Shopping',.905)],{})['category'],'Needs review')
    def test_personal_conflict(self):
        x=m('Festive collection','Browse new collections');b=decide(x);b['category']='Needs review';self.assertEqual(topic_decision(x,b,N,E,{'sender_confirmed':{'Work':3}})['category'],'Needs review')
    def test_phishing_model_only_caution(self):
        x=m('Special offer','Shop now for deals.');self.assertEqual(security_decision(x,decide(x),.999,.999,.95)['scam_tier'],'Caution / verify')
    def test_otp(self):
        x=m('Verification code','Your code is 123456. Never share your verification code.');self.assertNotEqual(security_decision(x,decide(x),.999,.999,.95)['scam_tier'],'Possible phishing / scam')
    def test_auth_untrusted(self):
        x=m('Hi','Hello',headers={'authentication-results':'mx.google.com; spf=pass; dkim=pass; dmarc=pass'});a=auth_observation(x);self.assertEqual(a['reported']['spf'],['pass']);self.assertIn('unverified',a['trust'])
    def test_account_history(self):
        x=m('Hello','Message body'); other=dict(x,id='other',account='different'); r=row(other,label='Personal'); h=history([r],x,np.array([1.,0.]),{'other':np.array([1.,0.])});self.assertEqual(h['nearest_reviewed'],[])
    def test_calibration_refuses_small(self): self.assertEqual(study([])['status'],'NOT READY')
    def test_real_head_fit(self):
        rng=np.random.default_rng(42);y=np.repeat([0,1,2],100);x=np.eye(3)[y]+rng.normal(0,.15,(len(y),3));model=fit(x,y);self.assertEqual(sum(model['report']['partitions'].values()),len(y));self.assertGreater(predict_head(model,np.array([0,1,0])),predict_head(model,np.array([0,0,1])));self.assertIn('fpr_upper_95',model['report']['test'])
    def test_threshold_and_spam(self):
        y=[0,0,1,1,2,2];p=[.1,.3,.9,.95,.7,.8];t=choose_threshold(y,p);a=security_metrics(y,p,t);self.assertEqual(a['spam_fpr'],0);self.assertEqual(a['recall'],1);self.assertGreater(a['fpr_upper_95'],.01)
    def test_public_loader(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'data.csv'
            with p.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['text','label']);
                for y in (0,1,2):
                    for i in range(20):w.writerow([f'category {chr(97+y)} distinct message {chr(97+i)} alphabetic token and content',y])
            data=load_public(p,15);self.assertEqual(len(data),45);self.assertEqual(len({x[2] for x in data}),45)
    def test_signature(self): self.assertEqual(signature('Visit https://example.invalid/a Order 123'),signature('visit https://example.invalid/b order 999'))
    def test_manifest_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);files={}
            for f in ['config.json','model.safetensors','tokenizer_config.json']:
                (p/f).write_text('fixture');files[f]={'sha256':digest(p/f)}
            (p/'PROVENANCE.json').write_text(json.dumps({'repo':MODELS['nli'],'revision':'fixture','files':files}));self.assertTrue(verify(p,'nli'));(p/'config.json').write_text('tamper');self.assertRaises(ValueError,verify,p,'nli')
    def test_mock_neural_pipeline(self):
        class Model:
            nli=None
            def predict(self,m):return N,E,np.array([1.,0.])
        x=m('Festive collection','Browse our latest offers');b=decide(x);d=evaluate_message(x,b,Model());self.assertEqual(d['category'],'Promotions');self.assertIn('scam_tier',d['context_nlp']);self.assertIn('v09',d)
    def test_report_private(self):
        x=m('PRIVATE MESSAGE','hidden');r=row(x,label='Personal');d=decide(x);d['v09']={'initial':{'baseline':'Needs review','decision':'Personal'}};r['decision']=json.dumps(d);a=report([r]);self.assertEqual(a['v09_on_confirmed']['accepted_precision'],1);self.assertNotIn('PRIVATE MESSAGE',json.dumps(a))
if __name__=='__main__':unittest.main()
