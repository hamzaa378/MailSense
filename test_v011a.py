import unittest,tempfile,json,tarfile,io,csv,sqlite3
from pathlib import Path
from data_v011a import record,topic_rows,triage_rows,enron_rows,audit,split_task,temporal,source_holdout
from evaluate_v011a import overlap,fingerprint
from annotate_v011a import save,get,report,validate
from external_v011a import read_spaphish
class DataTests(unittest.TestCase):
    def test_topic_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'t.json';p.write_text(json.dumps([{'subject':'Invoice','body':'Please see the attached invoice','labels':['Business','Finance & Bills','Reminders']}]))
            r=list(topic_rows(p))[0];self.assertEqual(r['topics'],['Finance','Work']);self.assertIsNone(r['importance']);self.assertIsNone(r['security'])
    def test_triage_axes(self):
        r=list(triage_rows([{'subject':'Notice','body':'Please check the new message','category':'phishing','priority':'urgent','action':'flag'}]))[0];self.assertEqual(r['topics'],[]);self.assertEqual(r['security'],'phishing');self.assertEqual(r['importance'],'High')
    def test_invalid(self):
        with self.assertRaises(ValueError):record('x','synthetic_seed','Test','Example message',topics=['spam'])
    def test_multilingual(self):
        r=record('x','human_annotated','परीक्षा','कल परीक्षा होगी',topics=['Academic'],lang='hi');self.assertEqual(r['language'],'hi');self.assertIn('परीक्षा',r['text'])
    def test_duplicate_conflict(self):
        a=record('a','synthetic_seed','Order 12','Your package is being dispatched',topics=['Shopping']);b=record('b','synthetic_seed','Order 34','Your package is being dispatched',topics=['Finance']);r,s=audit([a,b]);self.assertEqual(r,[]);self.assertEqual(s['conflicting_rows_quarantined'],2)
    def test_group_transitive(self):
        rows=[record('a','synthetic_seed','First topic','The project schedule is updated',sender='x',thread='t'),record('a','synthetic_seed','Second topic','Please read these financial notes',sender='x',thread='u'),record('a','synthetic_seed','Third topic','A different message about travel',sender='y',thread='u')];r,s=audit(rows);self.assertEqual(s['groups'],1)
    def test_source_holdout(self):
        rows=[{'source':'a','id':'1','group':'x'},{'source':'b','id':'2','group':'x'},{'source':'b','id':'3','group':'y'}];self.assertEqual(source_holdout(rows,'a'),{'train':['3'],'test':['1'],'excluded_linked':1})
    def test_temporal(self):
        rows=[dict(id='a',group='g',date='2020-01-01'),dict(id='b',group='g',date='2024-01-01'),dict(id='c',group='h',date='2020-01-01'),dict(id='d',group='j',date='')];r=temporal(rows,'2023-01-01');self.assertEqual(r['train'],['c']);self.assertEqual(r['test'],['b']);self.assertEqual(r['excluded_crossing_or_missing'],2)
    def test_small_split(self):
        r,_=audit([record('a','synthetic_seed','Subject','Email contents about an event',['Work'])]);self.assertEqual(split_task(r,'topic')['status'],'NOT READY')
    def test_enron(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.tar.gz'
            with tarfile.open(p,'w:gz') as t:
                for name,content in [('1/a.cats',b'1,1,2\n'),('1/a.txt',b'From: example@example.invalid\nSubject: Project\nDate: Mon, 1 Jan 2001 12:00:00 +0000\n\nPlease review the project schedule.')]:
                    info=tarfile.TarInfo(name);info.size=len(content);t.addfile(info,io.BytesIO(content))
            r=list(enron_rows(p))[0];self.assertEqual(r['topics'],['Work']);self.assertEqual(r['date'],'2001-01-01');self.assertTrue(r['sender_group'])
    def test_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ref.csv';q=Path(d)/'new.csv';p.write_text('text,label\nYour invoice number 123 is due tomorrow,0\n');q.write_text('text,label,source\nYour invoice number 456 is due tomorrow,legitimate,new\nAn unrelated warning about a suspicious request,phishing,new\n');rows,r=overlap(p,q);self.assertEqual(r['counts']['reference_overlap'],1);self.assertEqual(len(rows),1);self.assertFalse(r['independence_verified'])
    def test_spaphish(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.csv';p.write_text('Subject;Body;Label;Date\nAviso;Mensaje de prueba válido;0;2025-01-01\n',encoding='utf-8');r=list(read_spaphish(p))[0];self.assertEqual(r['security'],'legitimate');self.assertEqual(r['language'],'es')
    def test_annotations(self):
        from vault import connect
        with tempfile.TemporaryDirectory() as d:
            db=connect(d,'test-password-123');m={'subject':'Example','body':'Private sample text'};db.execute('INSERT INTO messages VALUES(?,?,?,?,?,?)',('Gmail','a','1',json.dumps(m),'{}',None));db.commit();row=db.execute('SELECT * FROM messages').fetchone();a={'topics':['Work'],'importance':None,'security':None,'language':'en','action':'unknown'};save(db,row,a);db.close();db=connect(d,'test-password-123');row=db.execute('SELECT * FROM messages').fetchone();self.assertEqual(get(db,row),a);self.assertEqual(report(db)['annotated'],1);db.execute('UPDATE messages SET data=?',(json.dumps({'subject':'changed','body':'Private sample text'}),));self.assertIsNone(get(db,db.execute('SELECT * FROM messages').fetchone()));db.close();self.assertNotIn(b'Private sample text',(Path(d)/'mail.vault').read_bytes())
    def test_cache_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'PROVENANCE.json').write_text('{}');(p/'model.safetensors').write_bytes(b'fake');a=fingerprint([('first',0,'x')],p);b=fingerprint([('second',0,'x')],p);self.assertNotEqual(a,b);self.assertNotEqual(a,fingerprint([('first',0,'x')],p,'cuda'))
if __name__=='__main__':unittest.main()
