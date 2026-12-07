"""Synthetic acceptance only; does not read real mail or production vaults."""
import argparse, importlib.util, json, os, secrets, tempfile, time
from email.message import EmailMessage
from pathlib import Path
from unittest.mock import patch
import app
from guard_bridge import scan
from integrated import summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--require-mailguard',action='store_true');p.add_argument('--model-dir');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    report={'scope':'synthetic only; not measured real-world accuracy','dependencies':{x:bool(importlib.util.find_spec(x)) for x in ('googleapiclient','google_auth_oauthlib','msal','cryptography','sklearn','xgboost','catboost','torch','transformers','yaml','yara_x','oletools','lief','capstone','tkinter')}}
    t=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='mailsense-acceptance-') as d,patch.object(app,'DATA',Path(d)),patch.dict(os.environ,{'MAILSENSE_TEST_PASSPHRASE':secrets.token_urlsafe(32)}):
        app.demo();app.reclassify()
        with app.connect() as db: report['demo']=summary(db.execute('SELECT * FROM messages').fetchall())
        assert report['demo']['totals']['messages']==8
        assert b'Security alert' not in (Path(d)/'mail.vault').read_bytes()
    report['vault_demo']='PASS'; report['demo_seconds']=round(time.monotonic()-t,3)
    for name,attachment in [('benign','notes.txt'),('executable_extension','invoice.pdf.exe')]:
        m=EmailMessage();m['From']='sender@example.invalid';m['To']='recipient@example.invalid';m.set_content('Synthetic security test');m.add_attachment(b'Synthetic inert content',maintype='application',subtype='octet-stream',filename=attachment)
        result=scan(m.as_bytes()); report.setdefault('mailguard',{})[name]=result
        if name=='executable_extension': assert 'Potentially executable attachment extension' in result.get('reasons',[])
    report['mailguard_full']='PASS' if all(r['status']=='complete' for r in report['mailguard'].values()) else 'NOT VERIFIED'
    report['transformer']='NOT RUN'
    if a.model_dir:
        from semantic import SemanticClassifier
        model=SemanticClassifier(a.model_dir,a.device);t=time.monotonic(); predictions=model.predict('Flight confirmation','Your boarding pass and departure gate are available.');assert predictions
        report['transformer']={'status':'INFERENCE PASS; category accuracy not established','synthetic_predictions':predictions,'seconds':round(time.monotonic()-t,3)}
    report['live_oauth']='NOT RUN';report['visual_gui']='NOT RUN'
    print(json.dumps(report,indent=2))
    if a.require_mailguard and report['mailguard_full']!='PASS': raise SystemExit('Full MailGuard requested but not verified.')
if __name__=='__main__':main()
