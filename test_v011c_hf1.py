import csv, tempfile, unittest, json, contextlib, io
from pathlib import Path
from external_v011a import read_spaphish, prepare

class SpaPhishHotfixTests(unittest.TestCase):
    def test_delimiters_and_dates(self):
        for delimiter,date in [(',', '31/08/2025'),(';','2025-08-31')]:
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'source.csv'
                with p.open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.writer(f,delimiter=delimiter);w.writerow(['subject','body','Label','date']);w.writerow(['Aviso','Texto, con; puntuación\ny salto de línea',1,date])
                r=list(read_spaphish(p));self.assertEqual(len(r),1);self.assertEqual(r[0]['date'],'2025-08-31');self.assertEqual(r[0]['security'],'phishing');self.assertIn('salto de línea',r[0]['text'])
    def test_short_exclusion(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=d/'source.csv';q=d/'ref.csv';out=d/'out'
            p.write_text('subject,body,Label,date\nShort,brief text,0,\nNotice,Long unrelated example text,1,01/02/2025\n',encoding='utf-8');q.write_text('text,label\nA different long reference message,0\n',encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):prepare(p,q,out)
            r=json.loads((out/'report.json').read_text());self.assertEqual(r['short_text_excluded_after_audit'],1);self.assertEqual(r['retained'],1)
    def test_ragged_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.csv';p.write_text('subject,body,Label,date\nOnly,partial\n',encoding='utf-8')
            with self.assertRaises(ValueError):list(read_spaphish(p))
if __name__=='__main__':unittest.main()
