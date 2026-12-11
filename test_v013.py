import unittest,tempfile,json,csv,datetime as dt
from pathlib import Path
import numpy as np
from email import policy
from email.parser import BytesParser
from acquire_v09 import digest
from english_seed_v013 import seeds,priority_seeds
from data_v011a import TOPICS,PRIORITY
from context_v013 import extract,resolve_date
from english_data_v013 import parse_zenodo,likely_english,extract_message
from research_v013 import isolate,axis_targets,train_axes,explain,group_gate,benchmark_metrics,read_topic_csv,enron_context,security_heads
from predict_v013 import predict

class V013Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r=seeds()+priority_seeds();i,a=isolate(r);cls.rows=[r[k] for k in i];cls.x=np.random.default_rng(13).normal(size=(len(i),32)).astype(np.float32);cls.bundle,cls.report=train_axes(cls.rows,cls.x)
    def test_all_heads_actual_fit(self):
        self.assertEqual(self.report['topic']['trained_labels'],16);self.assertEqual(self.report['importance']['trained_labels'],4);self.assertEqual(self.report['topic']['test_aggregate']['strict_coverage'],0);self.assertGreater(self.report['topic']['test_aggregate']['multilabel_rows'],0)
    def test_family_disjoint(self):
        g={}
        for r in self.rows:
            self.assertEqual(g.setdefault(r['audit_group'],r['part']),r['part'])
    def test_cross_split_removed(self):
        r=seeds()[:2];r[1]['part']='test';i,a=isolate(r);self.assertEqual(len(i),0);self.assertEqual(a['cross_partition_rows'],2)
    def test_partial_missing_not_negative(self):
        r=dict(topics=['Work'],partial_topic=True,importance=None);self.assertEqual(axis_targets([r],'topic','Academic')[0],-1);self.assertEqual(axis_targets([r],'topic','Work')[0],1)
    def test_explanation_parity(self):
        row=self.rows[0];h=explain(self.bundle,row,self.x[0],'topic','Academic');m=self.bundle['heads']['topic']['Academic'];z=self.bundle['features'].transform([row],self.x[:1],m['kind']);self.assertAlmostEqual(h['raw_logit'],float(m['model'][0].decision_function(z)[0]),places=5)
    def test_context_date_time(self):
        r=extract('Assignment','Please submit the report by 15 March 2027 at 17:00.');self.assertEqual(r['deadlines'][0]['date'],'2027-03-15');self.assertEqual(r['deadlines'][0]['time_text'],'17:00');self.assertEqual(r['priority'],'High');self.assertTrue(r['reminder_candidates'])
    def test_relative_anchor(self):
        self.assertIsNone(resolve_date('tomorrow'));self.assertEqual(resolve_date('tomorrow',dt.date(2026,12,31)),'2027-01-01');self.assertIsNone(resolve_date('next Monday'))
    def test_negated_quoted(self):
        r=extract('Update','No action required.\n> Please submit by tomorrow.\nOn Tuesday wrote:\nPlease pay by tomorrow.');self.assertFalse(r['actions']);self.assertFalse(r['deadlines'])
    def test_promotion_no_reminder(self):
        r=extract('Seasonal sale','Please register by 15 March 2027 for our promotional offer.');self.assertTrue(r['promotion_cue']);self.assertFalse(r['reminder_candidates']);self.assertEqual(r['priority'],'Low / informational')
    def test_incomplete(self):
        r=predict(self.bundle,{},self.rows[0],self.x[0],complete=False);self.assertEqual(r['topic_suggestions'],[]);self.assertFalse(r['production_ready'])
    def test_prediction_separate_axes(self):
        r=predict(self.bundle,{},self.rows[0],self.x[0]);self.assertIn('promotion_vs_spam',r);self.assertIsNone(r['promotion_vs_spam']['spam_model_candidate']);self.assertFalse(r['production_ready'])
    def test_group_confidence(self):
        self.assertGreater(group_gate(np.ones(200,dtype=int),np.full(200,.99),np.array(['same']*200)),1)
    def test_one_class_benchmark(self):
        r=benchmark_metrics([{'labels':{'phishing':1},'family':'a'}],np.array([.9]),.5);self.assertEqual(r['recall'],1);self.assertIsNone(r['precision']);self.assertIsNone(r['roc_auc'])
    def test_zenodo_schema_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.csv';m=Path(d)/'m.csv';p.write_text('Email Text,Email Type\nA long test message,Safe Email\n',encoding='utf-8');m.write_text('record_id,email_type,source_category,template_id\n1,Safe Email,generated_v3,SAFE_TEST\n',encoding='utf-8');self.assertEqual(parse_zenodo(p,m,1)[0]['labels']['phishing'],0);m.write_text('record_id,email_type,source_category,template_id\n2,Safe Email,generated_v3,SAFE_TEST\n');self.assertRaises(ValueError,parse_zenodo,p,m,1)
    def test_mime_text_only(self):
        msg=BytesParser(policy=policy.default).parsebytes(b'Subject: Example\nMIME-Version: 1.0\nContent-Type: multipart/mixed; boundary=x\n\n--x\nContent-Type: text/plain\n\nThis is the body.\n--x\nContent-Type: text/plain\nContent-Disposition: attachment; filename=secret.txt\n\nATTACHMENT NOT INCLUDED\n--x--\n');s,b=extract_message(msg);self.assertEqual(s,'Example');self.assertIn('This is the body',b);self.assertNotIn('ATTACHMENT',b)
    def test_language_heuristic(self):
        self.assertTrue(likely_english('This is a message for you and your team about the report that we have to review.'));self.assertFalse(likely_english('hola gracias buenos dias'))
    def test_real_import_requires_complete_labels(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.csv';m=Path(d)/'m.json';p.write_text('subject,body,topics,group\nExample,A sufficiently long body,Work,group1\n');meta=dict(source='real_test',license='test',annotation_protocol='fixture',collection_period='2026',origin='human_annotated_real_email',language='en',sha256=digest(p),complete_topic_annotation=False);m.write_text(json.dumps(meta));self.assertRaises(ValueError,read_topic_csv,p,m,'train');meta['complete_topic_annotation']=True;m.write_text(json.dumps(meta));self.assertEqual(read_topic_csv(p,m,'train')[0][0]['topics'],['Work'])
    def test_enron_refusal(self):
        self.assertIn('SKIPPED',enron_context([],np.zeros((0,32)))['status'])
    def test_security_heads_actual(self):
        # Real sklearn fit on fixture scores, frozen comparison mock. No trained real model assets.
        from unittest.mock import patch
        from research_v10 import partitions
        old=[];groups=[];rng=np.random.default_rng(13)
        for y in range(3):
            for j in range(48):old.append((f'This is the message for your team and we have to review the report number {j}',y,str(j)));groups.append(f'{y}:{j}')
        x=rng.normal(size=(len(old),32));x[:,0]+=np.array([r[1] for r in old]);g=np.array(groups)
        with patch('research_v013.infer',side_effect=lambda base,txt,xx:(None,np.full(len(txt),.4))):
            h,r=security_heads(old,x,g,{'threshold':.9});self.assertEqual(set(h),{'phishing','spam'});self.assertIn('strict_replay',r['phishing'])
