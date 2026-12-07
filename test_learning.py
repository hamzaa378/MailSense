import json, unittest
from dataclasses import asdict
from classifier import classify
from text_processing import html_text,topical_body,normalized_subject
from learning import Example,model_text,reviewed,readiness,fit,rank_ml,split,evaluate
from shadow import combine
from semantic import SemanticClassifier

class Tests(unittest.TestCase):
    def test_hidden(self):
        self.assertEqual(html_text('<div>hello</div><div hidden>invoice</div><script>order</script>').strip(),'hello')
    def test_quote_footer(self):
        self.assertEqual(topical_body('Hello\nUnsubscribe\nOn Monday wrote:\ninvoice'),'Hello')
    def test_unicode(self):
        self.assertEqual(normalized_subject('Re: Fwd: Ｈello'),'Hello')
    def test_masking(self):
        t=model_text('Re: Payment 123456','Do not send your PIN. https://a.com user@example.com')
        self.assertIn('Do not',t); self.assertIn('NUMTOKEN',t); self.assertIn('URLTOKEN',t); self.assertIn('EMAILTOKEN',t); self.assertNotIn('user@example.com',t)
    def test_no_auto_promotion(self):
        d=asdict(classify('Hi','See you later'))
        result=combine(d,[('Personal',.99),('Other',.01)],[('Personal',.99),('Other',.01)])
        self.assertEqual(result['category'],'Needs review')
    def test_model_disagreement(self):
        d=asdict(classify('Order confirmation','Order number 123. Estimated delivery tomorrow.'))
        self.assertEqual(d['category'],'Shopping')
        r=combine(d,[('Finance',.96),('Shopping',.04)],[])
        self.assertEqual(r['category'],'Needs review'); self.assertEqual(d['category'],'Shopping')
    def test_model_agreement(self):
        d=asdict(classify('Order confirmation','Order number 123. Estimated delivery tomorrow.'))
        self.assertEqual(combine(d,[('Shopping',.99),('Finance',.01)],[])['category'],'Shopping')
    def test_risk_not_overridden(self):
        d=asdict(classify('Security alert','Please send your password.'))
        self.assertEqual(combine(d,[('Security',.99),('Other',.01)],[])['category'],'Needs review')
    def test_missing_model(self):
        with self.assertRaises(ValueError): SemanticClassifier('nonexistent-model-dir')
    def test_reviewed_duplicates(self):
        def r(i,label,domain,thread='',subject='same',provider='Gmail'):
            return dict(provider=provider,account='a',id=str(i),correction=label,data=json.dumps(dict(subject=subject,body='body',sender='user@'+domain,thread=thread)))
        self.assertEqual(reviewed([r(1,'Work','a'),r(2,'Finance','b')]),[])
        self.assertEqual(len(reviewed([r(1,'Work','a'),r(2,'Work','b'),r(3,'Work','b',subject='demo',provider='Demo')])),1)
        rows=reviewed([r(1,'Work','a','thread',subject='one'),r(2,'Work','b','thread',subject='two')]); self.assertEqual(rows[0].group,rows[1].group)
    def test_ml_train_evaluate(self):
        rows=[Example(('Gmail','a',str(i)+c),f'{words} unique{i}',c,f'domain{i%10}', '') for i in range(30) for c,words in [('Finance','bank invoice balance payment'),('Travel','flight hotel departure boarding')]]
        self.assertTrue(readiness(rows)[0]); tr,te=split(rows); self.assertFalse({x.group for x in tr}&{x.group for x in te}); m=fit(tr)
        self.assertEqual(rank_ml(m,'flight boarding hotel')[0][0],'Travel'); self.assertEqual(rank_ml(m,'bank invoice payment')[0][0],'Finance'); self.assertEqual(rank_ml(m,''),[])
        report=evaluate(rows); self.assertEqual(report['train']+report['test'],60); self.assertEqual(len(report['thresholds']),4)
    def test_not_ready(self):
        self.assertFalse(readiness([])[0])
    def test_semantic_mock_inference(self):
        # Actual torch tensor operations; fake tokenizer/model to exercise window/scoring logic.
        import torch
        from types import SimpleNamespace
        from learning import LABELS
        calls=[]
        class Tokenizer:
            def __call__(self,premises,hypotheses,**kwargs):
                calls.append((premises,hypotheses)); return {'input_ids':torch.arange(len(hypotheses)).reshape(-1,1)}
        class Model:
            config=SimpleNamespace(max_position_embeddings=512)
            def __call__(self,input_ids):
                logits=torch.zeros((len(LABELS),3)); logits[LABELS.index('Travel'),2]=5; return SimpleNamespace(logits=logits)
        s=SemanticClassifier.__new__(SemanticClassifier); s.torch=torch; s.device='cpu'; s.tokenizer=Tokenizer(); s.model=Model(); s.entail=2; s.contra=0
        result=s.predict('Travel',' '.join(['holiday']*400)); self.assertEqual(result[0][0],'Travel'); self.assertGreater(len(calls),1); self.assertEqual(s.predict('',''),[])
