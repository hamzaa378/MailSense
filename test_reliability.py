import unittest
from dataclasses import asdict
import numpy as np
from classifier import classify
from learning import Example
from reliability import partitions, wilson, temperature, evaluate, Ensemble
from security import indicators


def examples():
    return [Example(('Gmail','demo',f'{i}-{c}'),f'{words} topic {i} variation {i%7}',c,f'domain{i%20}', '') for i in range(100) for c,words in [('Finance','bank invoice balance payment'),('Travel','flight hotel departure boarding'),('Academic','university semester exam coursework')]]


class ReliabilityTests(unittest.TestCase):
    def test_four_partitions(self):
        rows=examples(); parts=partitions(rows); self.assertEqual(sum(map(len,parts)),len(rows))
        for i,a in enumerate(parts):
            for b in parts[i+1:]: self.assertFalse({x.group for x in a}&{x.group for x in b})
    def test_insufficient_data(self):
        with self.assertRaises(ValueError): partitions(examples()[:10])
    def test_confidence_bound(self):
        self.assertLess(wilson(30,30),.98); self.assertGreater(wilson(200,200),.98); self.assertEqual(wilson(0,0),0)
    def test_temperature(self):
        p=np.array([[.8,.2],[.3,.7]]); self.assertTrue(np.allclose(temperature(p,1),p)); self.assertTrue(np.allclose(temperature(p,2).sum(1),1)); self.assertLess(temperature(p,2)[0,0],.8)
    def test_pipeline(self):
        model,r=evaluate(examples()); self.assertEqual(sum(r['partitions'].values()),300); self.assertTrue(0<=r['ece_top_label']<=1); self.assertEqual(r['test_confirmed_categories'],[]); self.assertEqual(model.proposal('flight hotel departure')['category'],'Needs review')
        self.assertEqual(model.proposal('')['category'],'Needs review'); self.assertEqual(model.proposal('unseen zzzzz qqqqq')['category'],'Needs review'); self.assertIn('Low similarity to training examples',model.proposal('unseen zzzzz qqqqq')['reasons'])
    def test_boost_pipeline(self):
        import importlib.util
        if not all(importlib.util.find_spec(x) for x in ('xgboost','catboost')): self.skipTest('Optional boosting dependencies absent')
        m,r=evaluate(examples(),boost=True); self.assertEqual(len(m.extra),2); self.assertEqual(len(r['models']),4); self.assertEqual(m.proposal('university coursework')['category'],'Needs review')
    def test_lookalike(self):
        self.assertTrue(indicators('','', 'billing@paypa1.com')); self.assertTrue(indicators('','','billing@paypal.com.evil.example')); self.assertFalse(indicators('','','billing@sub.paypal.com'))
    def test_ip_and_userinfo(self):
        self.assertEqual(len(indicators('','https://trusted.example@192.0.2.1/login','a@example.com')),2)
    def test_idn(self):
        self.assertTrue(indicators('','','user@xn--bcher-kva.example'))
    def test_risk_blocks_accepted(self):
        d=classify('Order confirmation','Order number 22. Estimated delivery tomorrow. https://192.0.2.1','sender@example.com'); self.assertEqual(d.category,'Needs review'); self.assertTrue(d.risk_evidence)
    def test_ordinary_link(self):
        self.assertFalse(indicators('','https://example.com/page','sender@example.com'))

if __name__=='__main__': unittest.main()
