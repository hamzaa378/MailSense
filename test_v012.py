import unittest,tempfile,csv,json
from pathlib import Path
import numpy as np
from research_v012 import read_spear,ro_row,screen_new,split4,experiment,enron_audit,structural,save_bundle
from cpu_benchmark_v012 import compare,quantize

class V012Tests(unittest.TestCase):
    def test_spear_formats(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.csv'
            for sep in (';',','):
                with p.open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.writer(f,delimiter=sep);w.writerow(['asunto','cuerpo_sanitizado','etiqueta']);w.writerow(['Mensaje','Cuerpo\ntexto, adicional',1]);w.writerow(['Otro','correo de trabajo',0])
                r=read_spear(p);self.assertEqual([x['labels']['spear_phishing'] for x in r],[1,0]);self.assertIn('\n',r[0]['body'])
            p.write_text('asunto;cuerpo_sanitizado;etiqueta\nx;y;9',encoding='utf-8')
            with self.assertRaises(ValueError):read_spear(p)
    def test_ro_axes_no_inference(self):
        r=ro_row({'id':3,'data':{'body':'Romanian email'},'annotation':{'choices':[{'name':'Is SPAM','value':'True'},{'name':'Needs Action from User','value':'False'},{'name':'Is Business-Related','value':'unknown'}]}});self.assertEqual(r['labels'],{'spam':1,'action_required':0});self.assertNotIn('phishing',r['labels'])
    def test_screen(self):
        r=lambda t,v:{'text':t,'labels':{'spam':v}}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ref.csv';p.write_text('text\nold reference email\n',encoding='utf-8');a,c=screen_new([r('protected text message',0),r('old reference email',0),r('new email template',0),r('new email template',1),r('separate text body',0)],['protected text message'],p);self.assertEqual(len(a),1);self.assertEqual(c['protected_overlap'],2);self.assertEqual(c['conflicts'],2)
    def test_split_refuse(self):
        with self.assertRaises(ValueError):split4([0,1]*10,['same']*20)
    def test_split_disjoint(self):
        y=np.tile([0,1],40);g=np.repeat(np.arange(40),2);p=split4(y,g);self.assertEqual(sum(map(len,p.values())),80);self.assertEqual(len(set(np.concatenate(list(p.values())))),80)
        for k,a in p.items():
            for j,b in p.items():
                if k!=j:self.assertFalse(set(g[a])&set(g[b]))
    def test_actual_experiment(self):
        y=np.tile([0,1],60);x=np.eye(2)[y];r=[{'text':'example text body '+str(i),'labels':{'spear_phishing':int(v)},'group':str(i//2)} for i,v in enumerate(y)];report,b=experiment(r,x,'spear_phishing',(x[:20],y[:20]));self.assertEqual(report['status'],'COMPLETE');self.assertEqual(report['test']['accuracy'],1);self.assertFalse(report['strict_gate']['feasible_nonzero']);self.assertIsNotNone(b);self.assertEqual(len(report['policy_candidates']),3);json.dumps(report,allow_nan=False)
    def test_group_audit(self):
        rows=[{'source':'berkeley_enron','topics':[('Work','Personal')[i%2]],'group':'large' if i<18 else str(i)} for i in range(24)];r=enron_audit(rows,np.eye(2)[np.arange(24)%2]);self.assertIn('UNBALANCED',r['status']);self.assertEqual(r['largest_group'],18);self.assertEqual(r['largest_group_holdout']['test'],18)
    def test_structure(self):
        self.assertEqual(len(structural('ordinary text')),8);self.assertTrue(np.isfinite(structural('')).all())
    def test_compare(self):
        x=np.eye(3);self.assertTrue(compare(x,x)['numerical_gate']);self.assertFalse(compare(x,x[::-1])['numerical_gate']);
        with self.assertRaises(ValueError):compare(x,np.zeros_like(x))
    def test_quantize_actual(self):
        import torch
        if not hasattr(getattr(getattr(torch,'ao',None),'quantization',None),'quantize_dynamic'):self.skipTest('Optional torch dynamic INT8 API unavailable')
        m=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.ReLU(),torch.nn.Linear(4,2)).eval()
        if not any(k in torch.backends.quantized.supported_engines for k in ('x86','fbgemm','qnnpack','onednn')):self.skipTest('Optional quantization backend unavailable')
        q=quantize(m);self.assertEqual(q(torch.ones(2,4)).shape,(2,2));self.assertNotEqual(type(q[0]),type(m[0]))
    def test_save_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            import joblib
            p=Path(d);(p/'model.safetensors').write_bytes(b'fake');h=save_bundle(p/'model.joblib',{},p);self.assertEqual(len(h),64);self.assertTrue(joblib.load(p/'model.joblib')['advisory_only'])
if __name__=='__main__':unittest.main()
