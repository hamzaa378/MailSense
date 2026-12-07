import unittest,tempfile,json,os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from vault import connect
from integrated import combined,summary,run
from test_v04 import message
PW='a synthetic test password only'

class VaultTests(unittest.TestCase):
    def test_encrypt_reopen(self):
        with tempfile.TemporaryDirectory() as d:
            with connect(d,PW) as db: db.execute('INSERT INTO messages VALUES(?,?,?,?,?,?)',('Gmail','private-address@example.invalid','secret-id','private-body-987','private-decision','Finance'))
            raw=(Path(d)/'mail.vault').read_bytes()
            for needle in (b'private-body-987',b'private-address',b'secret-id',b'private-decision',b'SQLite format 3'): self.assertNotIn(needle,raw)
            with connect(d,PW) as db: self.assertEqual(db.execute('SELECT correction FROM messages').fetchone()[0],'Finance')
    def test_wrong_password(self):
        with tempfile.TemporaryDirectory() as d:
            connect(d,PW).close();p=Path(d)/'mail.vault'; raw=p.read_bytes()
            with self.assertRaises(ValueError): connect(d,'wrong password only')
            self.assertEqual(p.read_bytes(),raw)
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            connect(d,PW).close();p=Path(d)/'mail.vault'; raw=p.read_bytes(); p.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
            with self.assertRaises(ValueError): connect(d,PW)
    def test_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            db=connect(d,PW)
            try:
                with self.assertRaises(RuntimeError): connect(d,PW)
            finally: db.close()
            connect(d,PW).close()
    def test_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                with connect(d,PW) as db:
                    db.execute('INSERT INTO messages VALUES(?,?,?,?,?,?)',('a','b','c','d','e',None));raise RuntimeError('abort')
            with connect(d,PW) as db: self.assertEqual(db.execute('SELECT COUNT(*) FROM messages').fetchone()[0],0)
    def test_atomic_write_failure(self):
        with tempfile.TemporaryDirectory() as d:
            db=connect(d,PW);p=Path(d)/'mail.vault';raw=p.read_bytes();db.execute('INSERT INTO messages VALUES(?,?,?,?,?,?)',('a','b','c','d','e',None))
            try:
                with patch('vault.os.replace',side_effect=OSError('synthetic disk error')):
                    with self.assertRaises(OSError): db.commit()
            finally: db.close()
            self.assertEqual(p.read_bytes(),raw)
            self.assertFalse(list(Path(d).glob('.vault-*.tmp')))
    def test_legacy_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'mail.db';p.write_bytes(b'old')
            with self.assertRaises(RuntimeError): connect(d,PW)
            self.assertEqual(p.read_bytes(),b'old')
    def test_short_password(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): connect(d,'short')

class PipelineTests(unittest.TestCase):
    def test_combined_no_promotion(self):
        m=message(subject='Hello',body='See you later')
        d=combined(m,{},SimpleNamespace(predict=lambda *_:[('Personal',.99),('Other',.01)]),SimpleNamespace(proposal=lambda _: {'category':'Personal'}));self.assertEqual(d['category'],'Needs review')
    def test_conflict(self):
        d=combined(message(),{},SimpleNamespace(predict=lambda *_:[('Finance',.98),('Shopping',.02)]),SimpleNamespace(proposal=lambda _: {'category':'Shopping'}));self.assertEqual(d['category'],'Needs review');self.assertIn('reliability',d);self.assertIn('shadow',d)
    def test_ensemble_abstention(self):
        self.assertEqual(combined(message(),{},ensemble=SimpleNamespace(proposal=lambda _: {'category':'Needs review'}))['category'],'Needs review')
    def test_failure(self):
        def fail(*_): raise RuntimeError('bad')
        self.assertEqual(combined(message(),{},semantic=SimpleNamespace(predict=fail))['category'],'Needs review')
    def test_risk(self):
        d=combined(dict(message(),mailguard={'status':'partial','verdict':None,'reasons':[]}),{},ensemble=SimpleNamespace(proposal=lambda _: {'category':'Shopping'}));self.assertEqual(d['category'],'Needs review')
    def test_excluded(self):
        d=combined(message(),{},ensemble=SimpleNamespace(proposal=lambda _: {'category':'Shopping'}),exclude=True);self.assertEqual(d['category'],'Needs review')
    def test_summary(self):
        d=combined(message(),{});s=summary([dict(provider='Gmail',correction='Finance',decision=json.dumps(d))]);self.assertEqual(s['categories'],{'Finance':1});self.assertEqual(s['totals']['reviewed'],1)
    def test_combined_database(self):
        import app
        with tempfile.TemporaryDirectory() as tmp,patch.object(app,'DATA',Path(tmp)),patch.dict(os.environ,{'MAILSENSE_TEST_PASSPHRASE':PW}):
            app.store([message('1'),message('2')]);
            with app.connect() as db: db.execute('UPDATE messages SET correction=? WHERE id=?',('Finance','1'))
            db=app.connect();run(db);db.close()
            with app.connect() as db:
                self.assertEqual(db.execute('SELECT correction FROM messages WHERE id=?',('1',)).fetchone()[0],'Finance');self.assertEqual(len(db.execute('SELECT * FROM messages').fetchall()),2)
if __name__=='__main__': unittest.main()
