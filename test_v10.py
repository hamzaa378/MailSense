import unittest,tempfile,json
from pathlib import Path
import numpy as np
from research_v10 import group_records,partitions,strict_threshold,train_experiment,infer,atomic_json
from topic_research_v10 import read_labels
class ResearchTests(unittest.TestCase):
    def test_template(self):
        r=[('Your order 123 is now ready for dispatch from our warehouse',0,'a'),('Your order 999 is now ready for dispatch from our warehouse',0,'b'),('Completely unrelated words about professional meeting minutes',2,'c')];g=group_records(r);self.assertEqual(g[0],g[1]);self.assertNotEqual(g[0],g[2])
    def test_source(self):
        r=[('one message',0,'a','source a'),('different message',1,'b','source a'),('other text',2,'c','source b')];g=group_records(r,True);self.assertEqual(g[0],g[1]);self.assertNotEqual(g[0],g[2])
    def test_no_source_fallback(self):
        with self.assertRaises(ValueError):group_records([('hi',0,'a')],True)
    def test_partition(self):
        y=np.tile([0,1,2],60);g=np.repeat(np.arange(60),3);p=partitions(y,g);self.assertEqual(sum(map(len,p.values())),180);self.assertEqual(len(set.union(*[set(g[v]) for v in p.values()])),60)
    def test_refuse_low_group(self):
        with self.assertRaises(ValueError):partitions(np.tile([0,1,2],4),np.repeat(np.arange(4),3))
    def test_low_evidence(self):
        self.assertFalse(strict_threshold([0,1,2],[.01,.99,.02])['feasible_nonzero'])
    def test_threshold(self):
        y=np.repeat([0,1,2],2000);p=np.repeat([.1,.9,.2],2000);r=strict_threshold(y,p);self.assertTrue(r['feasible_nonzero']);self.assertEqual(r['threshold'],.9)
    def test_actual_models(self):
        rng=np.random.default_rng(8);y=np.tile([0,1,2],60);groups=np.repeat(np.arange(60),3);texts=[['project meeting notes schedule','verify credentials suspicious account','discount purchase promotion'][c]+' unique '+str(i) for i,c in enumerate(y)];x=np.eye(3)[y]+rng.normal(0,.08,(len(y),3));r,b=train_experiment(texts,x,y,groups,boost=True,quick=True);self.assertEqual(len(r['models']),9);self.assertFalse(r['corpus_gate_pass']);p,ph=infer(b,texts[:3],x[:3]);self.assertEqual(p.shape,(3,3));self.assertTrue(np.isfinite(ph).all());self.assertEqual(r['deployment'],'ADVISORY ONLY; no production approval even if corpus gate passes')
    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.json';atomic_json(p,{'a':1});self.assertEqual(json.loads(p.read_text()),{'a':1})
    def test_label_reject(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.csv';p.write_text('text,label,group\nexample,1,a\n');self.assertRaises(ValueError,read_labels,p,'topic')
if __name__=='__main__':unittest.main()
