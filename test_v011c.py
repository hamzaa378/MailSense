import unittest,json,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
from refine_v011c import mining_weights,refine,predict_refined,metrics
from generalize_v011c import rank,route,bank,challenge,replay,report_summary,EXTRA,CHALLENGE
from data_v011a import TOPICS
from research_v10 import train_experiment
from external_v011c import evaluate

class Tests(unittest.TestCase):
    def test_mining(self):
        y=np.tile([0,1,2],30);x=csr_matrix(np.eye(3)[y]);g=np.repeat(np.arange(30),3);w,r=mining_weights(x,y,g);self.assertEqual(r,{'0':6,'1':6,'2':6});self.assertEqual((w==3).sum(),18)
    def test_refine_actual(self):
        rng=np.random.default_rng(13);y=np.tile([0,1,2],60);g=np.repeat(np.arange(60),3);texts=[['project meeting notes','fraud credential request','sale discount offer'][c]+' record '+str(i) for i,c in enumerate(y)];x=np.eye(3)[y]+rng.normal(0,.08,(len(y),3));_,b=train_experiment(texts,x,y,g,boost=False,quick=True);ref,r=refine(b,texts,x,y,g);p=predict_refined(ref,b,texts[:4],x[:4]);self.assertEqual(len(p),4);self.assertTrue(np.isfinite(p).all());self.assertFalse(r['production_ready']);self.assertEqual(sum(r['partitions'].values()),len(y))
    def test_groups(self):
        r=metrics(np.array([0,0,1,2]),np.array([.9,.8,.95,.1]),.5,np.array([0,0,1,2]));self.assertEqual(r['ham_groups'],1);self.assertEqual(r['ham_fpr'],1)
    def test_rank(self):
        t,s,m=rank(np.array([1.,0.]),['Work','Finance'],np.eye(2));self.assertEqual(t,'Work');self.assertEqual(m,1.)
    def test_topics_complete(self):
        self.assertEqual(set(EXTRA),set(TOPICS));self.assertEqual(set(x[0] for x in CHALLENGE),set(TOPICS));self.assertEqual(set(x[1] for x in CHALLENGE),{'en','hi','es'});self.assertEqual(len(CHALLENGE),32)
    def test_unsupported_advisory(self):
        m={'body_status':'full','body':'order ready','subject':'receipt'};self.assertEqual(route(m,'Needs review','Shopping',.9,.03,['Finance'],['Finance'],{'priority':'Normal'})[:2],('Shopping','prototype only'))
    def test_disagreement(self):
        m={'body_status':'full','body':'body text','subject':'subject'};self.assertEqual(route(m,'Work','Finance',.9,.03,['Work'],['Finance','Work'],{'priority':'Normal'})[0],'Uncertain')
    def test_open_set(self):
        m={'body_status':'full','body':'body text','subject':'subject'};self.assertEqual(route(m,'Work','Other',.99,.2,[],[],{'priority':'High'})[0],'Uncertain');self.assertEqual(route(m,'Work','Work',.9,.001,['Work'],['Work'],{'priority':'High'})[0],'Uncertain');m['body_status']='partial';self.assertEqual(route(m,'Work','Work',.9,.2,['Work'],['Work'],{'priority':'Unknown'})[0],'Uncertain')
    def test_bank_and_challenge(self):
        class E:
            def encode(self,texts,prefix='query: '):return np.tile([1.,0.],(len(texts),1))
        labels,c=bank(E());self.assertEqual(c.shape,(16,2));r=challenge(E(),{},labels,c);self.assertEqual(r['examples'],32)
    def test_replay_private(self):
        class E:
            def encode(self,texts):return np.tile([1.,0.],(len(texts),1))
        msg=dict(subject='PRIVATE-TEXT',body='Private email body',body_status='full',provider='Gmail',sender='private@example.invalid',id='1',account='a');row={'provider':'Gmail','data':json.dumps(msg),'decision':json.dumps({'category':'Needs review'})};b={'tasks':{'topic':{'labels':['Work'],'thresholds':[.5]}}}
        with patch('generalize_v011c.predict',return_value=np.array([[.8]])):
            r=replay([row],b,E(),['Work','Shopping'],np.eye(2))
        self.assertEqual(r['counts']['gmail'],1);self.assertNotIn('PRIVATE-TEXT',json.dumps(r));self.assertNotIn('private@example',json.dumps(r))
    def test_external_binary(self):
        rows=[{'text':'one','label':'legitimate'},{'text':'two','label':'phishing'}]
        with patch('external_v011c.infer',return_value=(None,np.array([.1,.9]))):r=evaluate(rows,{'threshold':.5},np.eye(2));self.assertEqual(r['baseline']['recall'],1.);self.assertIsNone(r['baseline']['spam_fpr'])
    def test_report_summary(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.json';p.write_text(json.dumps({'tasks':{'topic':{'selected_by_policy_macro_f1':'lr','labels':['Work'],'unsupported':[],'partitions':{},'test':{'lr':{'macro_f1':.8}},'enron_external':{'evaluated':10}}}}));self.assertEqual(report_summary(p)['topic']['enron_external']['evaluated'],10)
if __name__=='__main__':unittest.main()
