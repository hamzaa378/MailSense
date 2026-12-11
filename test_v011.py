import unittest,tempfile,json,os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from acquire_v09 import digest
from consolidated_v011 import verified_cache,summary,drift,adaptation,topic_audit,security_audit,text_diagnostic
from cpu_v011 import budget,configure
from test_v011b import fixture
from research_v011b import fit_task,enron_eval
from research_v10 import train_experiment,binary_metrics,infer

class ConsolidatedTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(budget('background',16),4);self.assertEqual(budget('balanced',15),7);self.assertEqual(budget('background',2),1)
        with self.assertRaises(ValueError):budget('maximum',4,5)
    def test_cpu_environment(self):
        with patch.dict(os.environ,{},clear=False):
            n,_=configure('background',1);self.assertEqual(n,1);self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'-1');self.assertEqual(os.environ['OMP_NUM_THREADS'],'1')
    def test_cache_read_only(self):
        with tempfile.TemporaryDirectory() as d, patch('consolidated_v011.fingerprint',return_value='abc'):
            root=Path(d)/'abc';root.mkdir();p=root/'0000000.npy';np.save(p,np.ones((3,384),dtype=np.float32));p.with_suffix('.sha256').write_text(digest(p));x,k=verified_cache([('a',0)]*3,'unused',d);self.assertEqual(x.shape,(3,384));self.assertEqual(k,'abc');p.with_suffix('.sha256').write_text('bad')
            with self.assertRaises(ValueError):verified_cache([('a',0)]*3,'unused',d)
    def test_wrong_cache_shape(self):
        with tempfile.TemporaryDirectory() as d,patch('consolidated_v011.fingerprint',return_value='abc'):
            root=Path(d)/'abc';root.mkdir();p=root/'0000000.npy';np.save(p,np.ones((3,2),dtype=np.float32));p.with_suffix('.sha256').write_text(digest(p))
            with self.assertRaises(ValueError):verified_cache([('a',0)]*3,'unused',d)
    def test_drift(self):
        a=np.eye(3);self.assertAlmostEqual(drift(a,a)['centroid_cosine'],1);self.assertEqual(drift(a,a)['mean_vector_l2_distance'],0)
    def test_text_privacy(self):
        r=text_diagnostic(['PRIVATE-SUBJECT\nPRIVATE-BODY']);self.assertNotIn('PRIVATE',json.dumps(r));self.assertEqual(r['rows'],1)
    def test_group_adaptation_actual(self):
        y=np.tile(['Work','Personal','Job and career'],15);rows=[dict(topics=[t],group=str(i//3)) for i,t in enumerate(y)];x=np.tile(np.eye(3),(15,1));p=np.tile([.9,.05,.05],(45,1));r=adaptation(rows,x,np.arange(45),p,['Work','Personal','Job and career']);self.assertEqual(r['status'],'COMPLETE');self.assertEqual(r['adapted']['accuracy'],1);self.assertEqual(sum(f['test'] for f in r['folds']),45)
    def test_adaptation_refuses_weak_support(self):
        r=adaptation([{'topics':['Work'],'group':'a'},{'topics':['Personal'],'group':'b'}],np.eye(2),np.arange(2),np.eye(2),['Work','Personal']);self.assertIn('SKIPPED',r['status'])
    def test_topic_parity_real_fit(self):
        rows,s,x=fixture();b,r=fit_task(rows,x,s,'topic',boost=False,quick=True);r['enron_external']=enron_eval(b,rows,x);report={'tasks':{'topic':r}};audit,h,p=topic_audit(rows,s,x,{'tasks':{'topic':b}},report);self.assertEqual(len(h),1);self.assertEqual(audit['batch_max_abs_difference'],0);self.assertEqual(audit['frozen_replay']['evaluated'],1);r['enron_external']['top1_accuracy']=-1
        with self.assertRaises(ValueError):topic_audit(rows,s,x,{'tasks':{'topic':b}},report)
    def test_security_components_actual(self):
        y=np.tile([0,1,2],60);x=np.eye(3)[y];g=np.repeat(np.arange(60),3);texts=[['project report update','credential account message','retail discount offer'][c]+' record '+str(i) for i,c in enumerate(y)];_,base=train_experiment(texts,x,y,g,boost=False,quick=True);sel=y!=2;rows=[{'text':t,'label':'phishing' if k else 'legitimate'} for t,k in zip(np.array(texts)[sel],y[sel])];_,p=infer(base,np.array(texts)[sel],x[sel]);old={'metrics':{'baseline':binary_metrics(y[sel],p,base['threshold'])}};r=security_audit(base,rows,x[sel],old);self.assertEqual(set(r['component_diagnostics']),set(base['models']));old['metrics']['baseline']['false_positives']=-1
        with self.assertRaises(ValueError):security_audit(base,rows,x[sel],old)
if __name__=='__main__':unittest.main()
