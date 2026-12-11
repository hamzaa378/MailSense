"""MailSense command line and local review dashboard. No email write operations."""
import argparse, json, sqlite3, os
from pathlib import Path
from dataclasses import asdict
from classifier import classify,CATEGORIES
from decision_pipeline import decide
from personalization import profile,review_priority
ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('MAILSENSE_DATA',str(ROOT/'private_data')))
def connect():
    from vault import connect as open_vault
    return open_vault(DATA)

def store(messages):
    with connect() as db:
        profiles=profile(db.execute('SELECT * FROM messages').fetchall())
        for m in messages:
            previous=db.execute('SELECT data FROM messages WHERE provider=? AND account=? AND id=?',(m['provider'],m['account'],m['id'])).fetchone()
            if previous and 'mailguard' not in m:
                old=json.loads(previous['data']); m=dict(m)
                if 'mailguard' in old:
                    from guard_bridge import incomplete
                    m['mailguard']=incomplete('Previously scanned message imported without a fresh scan')
            d=decide(m,profiles)
            db.execute('INSERT INTO messages(provider,account,id,data,decision) VALUES(?,?,?,?,?) ON CONFLICT(provider,account,id) DO UPDATE SET data=excluded.data,decision=excluded.decision',(m['provider'],m['account'],m['id'],json.dumps(m),json.dumps(d)))
    print(f'Saved and classified {len(messages)} messages locally.')

def reclassify():
    with connect() as db:
        rows=db.execute('SELECT * FROM messages').fetchall(); profiles=profile(rows)
        for r in rows:
            m=json.loads(r['data']); d=decide(m,profiles)
            db.execute('UPDATE messages SET decision=? WHERE provider=? AND account=? AND id=?',(json.dumps(d),r['provider'],r['account'],r['id']))
    print(f'Reclassified {len(rows)} local messages; corrections preserved.')

def demo():
    examples=[('University exam schedule','Your semester examination is approaching. See the class schedule.'),('Order confirmation','Order number 123. Estimated delivery tomorrow.'),('Interview scheduled','Please confirm attendance with the hiring manager.'),('Security alert','New login attempt. Do not share this code.'),('Special offer','Shop now with a promo code.'),('Hello','Can we talk later?'),('Invoice','Your account statement shows amount due. Delivery update and order number follow.'),('Account will be suspended','Please send your password immediately.')]
    store([dict(provider='Demo',account='synthetic',id=str(i),thread=str(i),subject=s,sender='sample@example.invalid',body=b,date='',headers={}) for i,(s,b) in enumerate(examples)])

def dashboard():
    import tkinter as tk
    from tkinter import ttk,messagebox
    db=connect(); root=tk.Tk(); root.title('MailSense v0.11a | Gmail research'); root.geometry('1250x780'); root.minsize(800,550)
    from inbox_filters import matches
    bar=ttk.Frame(root,padding=10); bar.pack(fill='x'); ttk.Label(bar,text='MailSense — read-only inbox',font=('Segoe UI',16,'bold')).pack(side='left')
    search=tk.StringVar(); ttk.Entry(bar,textvariable=search,width=34).pack(side='right',padx=8); ttk.Label(bar,text='Search:').pack(side='right')
    controls=ttk.Frame(root,padding=(10,0)); controls.pack(fill='x')
    provider=tk.StringVar(value='Gmail'); category=tk.StringVar(value='All'); status=tk.StringVar(value='All'); mailbox=tk.StringVar(value='All'); suggestion=tk.StringVar(value='All'); topic=tk.StringVar(value='All')
    from topic_routing import TOPICS
    from pilot import LABELS as PILOT_LABELS
    for label,var,values,width in [('Provider',provider,['All','Gmail','Outlook','Demo'],10),('Category',category,['All','Needs review']+list(PILOT_LABELS),18),('Suggested',suggestion,['All']+list(PILOT_LABELS),18),('Topic (provisional)',topic,['All','Unresolved']+list(CATEGORIES)+['Other']+list(TOPICS),22),('Status',status,['All','Routed for review','Unresolved topic','Needs review','Risk indicators','Review queue','Manually reviewed','Automatically categorized','Incomplete body','Not attachment-scanned','Context important','Possible phishing / scam','Security caution','Attachment warning'],22),('Mailbox',mailbox,['All','Unread','Starred','Important','Has attachments'],14)]:
        group=ttk.Frame(controls);group.grid(row=0 if label in ('Provider','Category','Suggested') else 1,column={'Provider':0,'Category':1,'Suggested':2,'Topic (provisional)':0,'Status':1,'Mailbox':2}[label],sticky='w',padx=(0,8),pady=2);ttk.Label(group,text=label).pack(anchor='w');ttk.Combobox(group,textvariable=var,values=values,state='readonly',width=width).pack()
    count=tk.StringVar();ttk.Label(root,textvariable=count,padding=(10,3)).pack(anchor='w')
    tree=ttk.Treeview(root,columns=('provider','subject','category','topic','priority','risk'),show='headings',height=12)
    for col,w in [('provider',85),('subject',330),('category',145),('topic',150),('priority',100),('risk',170)]: tree.heading(col,text='Topic (suggested)' if col=='topic' else col.title()); tree.column(col,width=w)
    tree.pack(fill='both',expand=True,padx=10); detail=tk.Text(root,height=14,wrap='word'); detail.pack(fill='both',expand=True,padx=10,pady=8); detail.configure(state='disabled')
    foot=ttk.Frame(root,padding=10); foot.pack(fill='x'); ttk.Label(foot,text='Correct category:').pack(side='left'); chosen=tk.StringVar(value='Other'); ttk.Combobox(foot,textvariable=chosen,values=list(PILOT_LABELS),state='readonly',width=22).pack(side='left',padx=8)
    rows={}
    def refresh(*args):
        tree.delete(*tree.get_children()); rows.clear()
        detail.configure(state='normal');detail.delete('1.0','end');detail.configure(state='disabled')
        records=db.execute('SELECT * FROM messages ORDER BY rowid DESC').fetchall()
        for i,r in enumerate(sorted(records,key=lambda r: -json.loads(r['decision']).get('v09',{}).get('annotation_priority',review_priority(json.loads(r['decision']))) if status.get()=='Review queue' else 0)):
            m=json.loads(r['data']); d=json.loads(r['decision']); cat=r['correction'] or d['category']; risk=bool(d['risk_evidence'])
            if not matches(r,m,d,provider.get(),category.get(),status.get(),mailbox.get(),search.get(),suggestion.get(),topic.get()): continue
            rows[str(i)]=r; tree.insert('', 'end',iid=str(i),values=(r['provider'],m['subject'],cat,r['correction'] or ((d['routing']['topic']+' [?]' if d['routing']['tier']=='weak suggestion' else d['routing']['topic']) if d.get('routing',{}).get('topic') else (cat if cat!='Needs review' else 'Unresolved')),d.get('context_nlp',{}).get('priority','Not evaluated'),d.get('context_nlp',{}).get('scam_tier','Review' if risk else 'No obvious indicators')))
        count.set(f'{len(rows)} of {len(records)} local messages | Mailbox metadata reflects last import | Inherited v0.9 categories experimental')
    def selected(event=None):
        s=tree.selection()
        if not s: return
        r=rows[s[0]]; m=json.loads(r['data']); d=json.loads(r['decision']); chosen.set(r['correction'] or (d['suggested'] if d['suggested'] in PILOT_LABELS else 'Other'))
        lines=[f"From: {m['sender']}",f"Account: {m['account']}",f"Subject: {m['subject']}",f"Decision: {r['correction'] or d['category']} | Suggestion: {d['suggested']}",f"Rule evidence score: {d['score']} (not a probability) | Margin: {d['margin']}",f"Priority: {d['priority']} | Risk: {d['risk']}", 'Evidence: '+('; '.join(d['evidence']+d['risk_evidence']) or 'None'),'Review reasons: '+('; '.join(d.get('review_reasons',[])) or 'None'),'Secondary categories: '+(', '.join(d.get('secondary_categories',[])) or 'None'),'Action: '+d.get('action','Not evaluated'),'MailGuard: '+json.dumps(d.get('mailguard',{'status':'not_requested'})),'Context: '+json.dumps(d.get('context',{})),'Subcategories: '+', '.join(d.get('subcategory_suggestions',[])),'Experimental model suggestions: '+json.dumps(d.get('shadow',{}),ensure_ascii=False),'Context NLP: '+json.dumps(d.get('context_nlp',{}),ensure_ascii=False),'v0.9 experimental intelligence: '+json.dumps(d.get('v09',{}),ensure_ascii=False),'Pilot evidence: '+json.dumps(d.get('pilot',{}),ensure_ascii=False),'Provisional topic: '+json.dumps(d.get('routing',{}),ensure_ascii=False),'Gmail evidence: '+json.dumps(d.get('gmail_intelligence',{}),ensure_ascii=False),'Gmail labels: '+json.dumps(m.get('gmail_labels','unknown')),'Body status: '+m.get('body_status','legacy_unknown'),'Reliability proposal: '+json.dumps(d.get('reliability',{}),ensure_ascii=False),'',m['body']]
        detail.configure(state='normal'); detail.delete('1.0','end'); detail.insert('1.0','\n'.join(lines)); detail.configure(state='disabled')
    def correct():
        s=tree.selection()
        if not s: return
        r=rows[s[0]]; db.execute('UPDATE messages SET correction=? WHERE provider=? AND account=? AND id=?',(chosen.get(),r['provider'],r['account'],r['id'])); 
        try: db.commit()
        except Exception:
            messagebox.showerror('Save failed','Encrypted save failed. Close the app and reopen the last saved vault.'); root.destroy(); return
        refresh(); detail.configure(state='normal'); detail.delete('1.0','end'); detail.configure(state='disabled'); messagebox.showinfo('Saved','Correction saved locally. No email provider changes were made.')
    ttk.Button(foot,text='Save correction',command=correct).pack(side='left'); ttk.Button(foot,text='Refresh',command=refresh).pack(side='right'); tree.bind('<<TreeviewSelect>>',selected); 
    for var in (provider,category,status,mailbox,search,suggestion,topic): var.trace_add('write',refresh)
    refresh(); root.mainloop(); db.close()

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='cmd',required=True)
    sh=s.add_parser('shadow'); sh.add_argument('--supervised',action='store_true'); sh.add_argument('--model-dir'); sh.add_argument('--device',choices=['cpu','cuda'],default='cpu'); s.add_parser('reclassify'); s.add_parser('demo'); s.add_parser('ui'); g=s.add_parser('gmail'); g.add_argument('--credentials',required=True); g.add_argument('--limit',type=int,default=50); o=s.add_parser('outlook'); o.add_argument('--client-id',required=True); o.add_argument('--limit',type=int,default=50); g.add_argument('--scan-mailguard',action='store_true'); o.add_argument('--scan-mailguard',action='store_true'); em=s.add_parser('scan-eml'); em.add_argument('path')
    e=s.add_parser('reliability'); e.add_argument('--boost',action='store_true'); e.add_argument('--shadow',action='store_true')
    c=s.add_parser('combined'); c.add_argument('--model-dir'); c.add_argument('--device',choices=['cpu','cuda'],default='cpu'); c.add_argument('--ensemble',action='store_true'); c.add_argument('--boost',action='store_true'); s.add_parser('stats'); s.add_parser('audit'); pp=s.add_parser('pilot'); pp.add_argument('--model-dir'); pp.add_argument('--device',choices=['cpu','cuda'],default='cpu'); s.add_parser('pilot-report')
    i=s.add_parser('intelligence');i.add_argument('--models',required=True);i.add_argument('--head');i.add_argument('--device',choices=['cpu','cuda'],default='cpu');s.add_parser('intelligence-report');s.add_parser('topic-calibration')
    a=p.parse_args()
    if a.cmd=='demo': demo()
    elif a.cmd=='ui': dashboard()
    elif a.cmd=='scan-eml':
        from guard_bridge import scan,MAX_RAW
        with open(a.path,'rb') as f: print(json.dumps(scan(f.read(MAX_RAW+1)),indent=2))
    elif a.cmd=='intelligence':
        from intelligence_v09 import run
        db=connect()
        try: run(db,a.models,a.device,a.head)
        finally: db.close()
    elif a.cmd in ('intelligence-report','topic-calibration'):
        if a.cmd=='intelligence-report': from intelligence_v09 import report as f
        else: from topic_policy_v09 import study as f
        db=connect()
        try: print(json.dumps(f(db.execute('SELECT * FROM messages').fetchall()),indent=2))
        finally: db.close()
    elif a.cmd=='pilot':
        from pilot import run
        db=connect()
        try: run(db,a.model_dir,a.device)
        finally: db.close()
    elif a.cmd=='pilot-report':
        from pilot import report
        with connect() as db: print(json.dumps(report(db.execute('SELECT * FROM messages').fetchall()),indent=2))
    elif a.cmd=='audit':
        from quality_audit import audit
        with connect() as db: print(json.dumps(audit(db.execute('SELECT * FROM messages').fetchall()),indent=2))
    elif a.cmd=='stats':
        from integrated import summary
        with connect() as db: print(json.dumps(summary(db.execute('SELECT * FROM messages').fetchall()),indent=2))
    elif a.cmd=='combined':
        from integrated import run
        db=connect()
        try: run(db,a.model_dir,a.device,a.ensemble,a.boost)
        finally: db.close()
    elif a.cmd=='reclassify': reclassify()
    elif a.cmd=='reliability':
        from reliability_run import run
        db=connect()
        try: run(db,a.boost,a.shadow)
        finally: db.close()
    elif a.cmd=='shadow':
        from shadow import run
        db=connect()
        try: run(db,a.model_dir,a.device,a.supervised)
        finally: db.close()
    else:
        if not 1<=a.limit<=500: p.error('limit must be 1–500')
        from providers import gmail,outlook
        store(gmail(a.credentials,a.limit,a.scan_mailguard) if a.cmd=='gmail' else outlook(a.client_id,a.limit,a.scan_mailguard))
if __name__=='__main__': main()
