import unittest,tempfile,tarfile,io
from pathlib import Path
import numpy as np
from research_v014 import support,binary_indices,complete_support,gate,measure,advisory_threshold,experiment,split_raw,predict_head
from context_v014 import priority_review,security_review,challenge_report
from english_data_v014 import parse_archive
from research_v013 import EmailFeatures

class V014Tests(unittest.TestCase):
    def fixture(self):
        y=np.tile(np.repeat([0,1,2],8),4);g=np.array([f'g{i}' for i in range(len(y))]);parts={k:np.arange(i*24,(i+1)*24) for i,k in enumerate(('train','calibration','policy','test'))};x=np.random.default_rng(140).normal(size=(len(y),8));x[:,0]+=y*2;text=['This is an email for you and your team about a report.' for _ in y];return y,g,parts,x,text
    def test_support_missing_class(self):
        y,g,p,x,t=self.fixture();eligible=y!=2;r=support(y,g,p,eligible);self.assertEqual(r['train']['2']['rows'],0);self.assertEqual(r['train']['1']['groups'],8)
    def test_binary_recovery_without_third_class(self):
        y,g,p,x,t=self.fixture();p={k:v[y[v]!=2] for k,v in p.items()};h,r=experiment(x,t,y,g,p,1);self.assertEqual(r['status'],'COMPLETE');self.assertIsNotNone(h);self.assertEqual(r['test_strict']['recall'],0)
    def test_axis_specific_refusal(self):
        y,g,p,x,t=self.fixture();p={k:v[y[v]!=2] for k,v in p.items()};h,r=experiment(x,t,y,g,p,2);self.assertIsNone(h);self.assertIn('SKIPPED',r['status'])
    def test_binary_unknown_not_negative(self):
        y,g,p,x,t=self.fixture();self.assertTrue(all(set(y[v])=={0,1} for v in binary_indices(y,p,1).values()))
    def test_strict_group_bound(self):
        y=np.r_[np.zeros(2000),np.ones(20)];p=np.r_[np.zeros(2000),np.ones(20)];g=np.array(['same']*2000+[str(i) for i in range(20)]);self.assertFalse(gate(y,p,g,1)['feasible_nonzero']);g=np.arange(len(y));self.assertTrue(gate(y,p,g,1)['feasible_nonzero'])
    def test_advisory_fpr(self):
        y=np.array([0]*40+[1]*20);p=np.linspace(0,1,len(y));t=advisory_threshold(y,p,1);self.assertLessEqual(float((p[y==0]>=t).mean()),.05)
    def test_one_class_control(self):
        r=measure(np.zeros(3,int),np.array([.1,.6,.2]),np.arange(3),1,.5);self.assertIsNone(r['roc_auc']);self.assertIsNone(r['precision']);self.assertAlmostEqual(r['fpr'],1/3)
    def test_control_group_excluded(self):
        d,c=split_raw([{'group':'a','role':'development'},{'group':'a','role':'control'},{'group':'b','role':'development'}]);self.assertEqual(d.tolist(),[2]);self.assertEqual(c.tolist(),[1])
    def test_priority_and_promotion(self):
        self.assertTrue(priority_review('Review','Please review the report by noon.')['priority_review']);self.assertFalse(priority_review('Coupon','Special offer expires tonight; please shop now.')['priority_review']);self.assertFalse(priority_review('Update','Please pay by tomorrow.',False)['priority_review'])
    def test_priority_diagnostic(self):
        r=challenge_report();self.assertEqual(r['rows'],24);self.assertGreater(r['metrics']['v014']['recall'],r['metrics']['v013']['recall'])
    def test_header_trust(self):
        a=security_review('Invoice','Routine update','a@example.com','b@example.net',{'dmarc':'fail'});self.assertFalse(any('DMARC' in s for s in a['indicators']));b=security_review('Invoice','Routine update','a@example.com','b@example.net',{'dmarc':'fail'},True);self.assertTrue(any('DMARC' in s for s in b['indicators']));self.assertFalse(b['safe_verdict'])
    def test_archive_tar_no_extract(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture.bz2';raw=b'Subject: Meeting\n\nThis is a message for you and your team about the report that we have to review.'
            with tarfile.open(p,'w:bz2') as t:
                item=tarfile.TarInfo('easy_ham/00001.example');item.size=len(raw);t.addfile(item,io.BytesIO(raw));s=tarfile.TarInfo('00002.link');s.type=tarfile.SYMTYPE;s.linkname='../../outside';t.addfile(s)
            r,a=parse_archive(p,'20030228_easy_ham.tar.bz2');self.assertEqual(len(r),1);self.assertEqual(r[0]['labels']['class'],0);self.assertEqual(len(list(Path(d).iterdir())),1)
    def test_feature_block_boundaries(self):
        rr=[{'subject':'subject word','body':'body phrase common'},{'subject':'second word','body':'body phrase common'}];f=EmailFeatures().fit(rr);x=np.ones((2,5));z=f.transform(rr,x,'separated_hybrid');blocks=f.blocks(5,'separated_hybrid');self.assertEqual(blocks[1],('context',5,13));self.assertEqual(blocks[-1][2],z.shape[1])
    def test_transfer_and_ood(self):
        y,g,p,x,t=self.fixture();a=p['train'];a=a[np.isin(y[a],[0,1])];h,r=experiment(x,t,y,g,p,1,(x[a], [t[i] for i in a],y[a]));self.assertEqual(len(r['policy_candidates']),4);s,o=predict_head(h,x[:3],t[:3]);self.assertEqual(len(s),3);self.assertEqual(o.dtype,bool)
    def test_priority_replay_parity(self):
        from unittest.mock import patch
        import joblib
        from research_v014 import priority_replay
        from research_v013 import EmailFeatures
        from sklearn.linear_model import LogisticRegression
        from acquire_v09 import digest
        r=[dict(subject='Report',body='Please submit the report by noon.',text='Report\nPlease submit the report by noon.',part='test',importance='High',audit_group='a'),dict(subject='Notice',body='This is a routine general notice.',text='Notice\nThis is a routine general notice.',part='test',importance='Normal',audit_group='b')]
        x=np.array([[1.,0.],[0.,1.]],dtype=np.float32);f=EmailFeatures().fit([dict(subject='Report',body='common report text'),dict(subject='Notice',body='common report text')]);z=f.transform(r,x,'semantic_context');m=LogisticRegression().fit(z,[1,0]);cal=LogisticRegression().fit(m.decision_function(z).reshape(-1,1),[1,0]);h={'model':(m,cal),'kind':'semantic_context','threshold':.5}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'model.safetensors').write_bytes(b'fixture');b={'schema':'v013.1','encoder_sha256':digest(p/'model.safetensors'),'heads':{'importance':{'High':h}},'features':f};joblib.dump(b,p/'english_topics.joblib');prev={'topic_priority':{'bundle_sha256':digest(p/'english_topics.joblib'),'metrics':{'importance':{'labels':{'High':{'test':{'rows':2,'positives':1,'recall':1.0}}}}}}}
            with patch('research_v014.seeds',return_value=r),patch('research_v014.priority_seeds',return_value=[]),patch('research_v014.old_train',return_value=([],np.array([],int))),patch('research_v014.isolate',return_value=(np.arange(2),{})),patch('research_v014.verified_cache',return_value=(x,'fixture')):
                rep=priority_replay([],{},p,p,prev);self.assertEqual(rep['frozen_high_head']['recall'],1);self.assertEqual(rep['rows'],2)
