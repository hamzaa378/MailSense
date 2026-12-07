"""Bounded read-only MIME scanning and fail-closed local review."""
import json,subprocess,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MAX_RAW=12*1024*1024

def incomplete(reason): return {'status':'incomplete','verdict':None,'reasons':[reason]}

def scan(raw):
    if not isinstance(raw,bytes) or not raw or len(raw)>MAX_RAW: return incomplete('Raw MIME unavailable or exceeds scan size limit')
    try:
        # Upstream file analysis has its own subprocess isolation; this adds a wall-clock bound.
        proc=subprocess.run([sys.executable,str(ROOT/'guard_worker.py')],input=raw,cwd=ROOT,capture_output=True,timeout=35,check=False,env={**{k:v for k,v in os.environ.items() if k.upper() in ('PATH','SYSTEMROOT','WINDIR','TEMP','TMP','TMPDIR','SYSTEMDRIVE','COMSPEC','LANG','LC_ALL')},'PYTHONPATH':str(ROOT/'vendor'/'mailguard')})
        if proc.returncode or len(proc.stdout)>65536: return incomplete('Attachment scanner failed')
        r=json.loads(proc.stdout)
        if not isinstance(r,dict) or r.get('status') not in ('complete','partial','incomplete') or r.get('verdict') not in (None,'allow','quarantine','reject','strip') or not isinstance(r.get('reasons'),list): return incomplete('Invalid attachment scan output')
        if r['status']=='complete' and r['verdict'] is None: return incomplete('Missing scanner verdict')
        return r
    except (OSError,ValueError,subprocess.TimeoutExpired): return incomplete('Attachment scan failed or timed out')

def apply(d,report):
    d=dict(d); report=report or {'status':'not_requested','verdict':None,'reasons':[]}; d['mailguard']=report
    if report.get('status')=='not_requested': return d
    reasons=[]
    if report.get('status')!='complete': reasons.append('MailGuard inspection incomplete or partial')
    if report.get('verdict')!='allow' and report.get('verdict') is not None: reasons.append('MailGuard policy flagged message: '+str(report['verdict']))
    reasons+=['MailGuard: '+str(x) for x in report.get('reasons',[])[:20]]
    if reasons:
        d['risk_evidence']=list(dict.fromkeys(d.get('risk_evidence',[])+reasons)); d['risk']='Review risk indicators'; d['category']='Needs review'; d['status']='needs review'; d['review_reasons']=list(dict.fromkeys(d.get('review_reasons',[])+['Attachment or MIME security review required']))
    return d
