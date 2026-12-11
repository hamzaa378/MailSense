import unittest,tempfile,json
from pathlib import Path
import numpy as np
from data_v011a import TOPICS
from research_v011b import task_data,thresholds,metrics,fit_task,predict,enron_eval,load_prepared,PARTS
from acquire_v09 import digest
from research_v10 import atomic_json

def fixture():
    rows=[];splits={t:{'supported':l,'partitions':{k:[] for k in PARTS}} for t,l in [('topic',['Finance','Travel','Work']),('importance',['High','Normal'])]};rng=np.random.default_rng(611);emb=[]
    for i,k in enumerate(PARTS):
        for j in range(30):
            z=j%3;label=['Finance','Travel','Work'][z];priority=['High','Normal'][j%2];act=['reply','archive'][j%2];rid=f'{i}-{j}';rows.append(dict(id=rid,group=rid,origin='synthetic_seed',topics=[label],importance=priority,action=act,text=['invoice banking payment','train booking tickets','project meeting work'][z]+' '+priority+' '+str(j)));emb.append(np.eye(3)[z]+rng.normal(0,.04,3));
            for t in splits:splits[t]['partitions'][k].append(rid)
    rows.append(dict(id='multi',group='0-0',origin='synthetic_seed',topics=['Finance','Work'],importance=None,action=None,text='invoice work project'));emb.append([.7,0,.7]);rows.append(dict(id='human',group='human',origin='human_annotated',topics=['Work'],importance=None,action=None,text='project work meeting'));emb.append([0,0,1]);return rows,splits,np.array(emb)

class V011B(unittest.TestCase):
    def test_frozen_multilabel(self):
        rows,s,x=fixture();data,y,l,idx,_,_=task_data(rows,s,'topic');self.assertEqual(y.sum(1).max(),2);self.assertIn(len(rows)-2,data[idx['train']]);self.assertNotIn(len(rows)-1,data)
        groups=[{rows[i]['group'] for i in data[idx[p]]} for p in PARTS];self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
    def test_reject_crossing(self):
        rows,s,x=fixture();s['topic']['partitions']['test'].append('0-0');
        with self.assertRaises(ValueError):task_data(rows,s,'topic')
    def test_human_group_rejected(self):
        rows,s,x=fixture();rows[-1]['group']='0-0'
        with self.assertRaises(ValueError):task_data(rows,s,'topic')
    def test_threshold_no_evidence(self):
        t,s=thresholds([1,1,0],[.9,.8,.1]);self.assertEqual(s,1.000001);self.assertLessEqual(t,.8)
    def test_ties(self):
        t,s=thresholds([1,0,1],[.8,.8,.8]);self.assertEqual(t,.8);self.assertEqual(s,1.000001)
    def test_metrics(self):
        y=np.array([[1,0],[0,1]]);m=metrics(y,y*.9+.05,[.5,.5],[1.1,1.1],['a','b']);self.assertEqual(m['macro_f1'],1);self.assertIsNone(m['strict_label_precision'])
    def test_fit_all(self):
        rows,s,x=fixture()
        for task in ('topic','importance','action'):
            b,r=fit_task(rows,x,s,task,boost=False,quick=True);self.assertIn(b['selected'],r['policy']);p=predict(b,[rows[0]['text']],x[:1]);self.assertEqual(p.shape,(1,len(b['labels'])));self.assertTrue(np.isfinite(p).all())
            if task=='topic':self.assertEqual(enron_eval(b,rows,x)['evaluated'],1)
    def test_boosters(self):
        rows,s,x=fixture();b,r=fit_task(rows,x,s,'topic',boost=True,quick=True);self.assertTrue({'xgboost','catboost','lightgbm','mean_ensemble'}<=set(r['test']))
    def test_integrity(self):
        rows,s,x=fixture()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);atomic_json(p/'records.json',rows);atomic_json(p/'splits.json',s);atomic_json(p/'report.json',{'records_sha256':digest(p/'records.json'),'splits_sha256':digest(p/'splits.json')});self.assertEqual(len(load_prepared(p)[0]),len(rows));(p/'records.json').write_text('[]');
            with self.assertRaises(ValueError):load_prepared(p)
    def test_unsupported_exclusion(self):
        rows,s,x=fixture();rows[-2]['topics']=['Academic'];data,y,l,idx,ex,_=task_data(rows,s,'topic');self.assertNotIn('Academic',l);self.assertEqual(ex['unsupported_label'],1)
    def test_shadow_private_and_unsupported(self):
        from unittest.mock import patch
        from shadow_v011b import shadow
        class FakeEmbed:
            def encode(self,texts,prefix='query: '):return np.tile([1.,0.,0.],(len(texts),1))
        private='PRIVATE-EXAMPLE-STRING'
        m=dict(subject=private,body='Example personal message',sender='sender@example.invalid',provider='Gmail',account='a',id='1',body_status='full')
        records=[dict(provider='Gmail',data=json.dumps(m),decision=json.dumps({'category':'Needs review'}))]
        bundle={'tasks':{'topic':{'labels':['Work','Finance'],'thresholds':[.5,.5],'strict_thresholds':[.7,.7]},'importance':{'labels':['High','Normal'],'thresholds':[.5,.5]}}}
        with patch('shadow_v011b.prototype',return_value=(['Academic'],np.array([[1.,0.,0.]]))),patch('shadow_v011b.predict',return_value=np.array([[.9,.1]])):
            r=shadow(records,bundle,FakeEmbed())
        self.assertEqual(r['counts']['strict_candidate_messages'],0);self.assertEqual(r['counts']['unsupported_prototype_top'],1);self.assertEqual(r['dataset_action_suggestions'],{'Not trained':1});self.assertNotIn(private,json.dumps(r))
if __name__=='__main__':unittest.main()
