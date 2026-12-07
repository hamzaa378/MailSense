"""Bounded Gmail full-format MIME extraction, no remote HTML rendering.
Only inline textual body parts are fetched, never file attachments.
"""
import base64,re
from email.message import Message
from text_processing import html_text,clean_body
from html_security import indicators
MAX_PART=256*1024
MAX_TOTAL=512*1024
MAX_NODES=120

def extract(payload,fetch_text=None,snippet=''):
    risk=[]; partial=False; budget=MAX_TOTAL; nodes=0; attachment_count=0
    def walk(p,depth=0):
        nonlocal partial,budget,nodes,attachment_count
        nodes+=1
        if depth>20 or nodes>MAX_NODES: partial=True; return ''
        headers={str(h.get('name','')).lower():str(h.get('value','')) for h in p.get('headers',[])}
        mime=str(p.get('mimeType','')).lower(); info=p.get('body',{}) or {}
        if p.get('filename') or 'attachment' in headers.get('content-disposition','').lower() or mime=='message/rfc822':
            attachment_count+=1; return ''
        children=p.get('parts',[]) or []
        if children:
            # Inspect both text alternatives for URL mismatch; select plain text if present.
            vals=[(c.get('mimeType',''),walk(c,depth+1)) for c in children[:MAX_NODES]]
            if len(children)>MAX_NODES: partial=True
            if mime=='multipart/alternative': return next((v for t,v in vals if t=='text/plain' and v.strip()),next((v for _,v in vals if v.strip()),''))
            return '\n'.join(v for _,v in vals if v.strip())
        if mime not in ('text/plain','text/html'): return ''
        data=info.get('data',''); size=info.get('size')
        if isinstance(size,int) and (size>MAX_PART or size>budget): partial=True;return ''
        if not data and info.get('attachmentId'):
            # Gmail may store large inline text in an attachment resource. Size must be known and bounded.
            if fetch_text is None or not isinstance(size,int) or size<0: partial=True;return ''
            try: data=fetch_text(info['attachmentId']).get('data','')
            except Exception: partial=True;return ''
        if not data:
            if isinstance(size,int) and size>0: partial=True
            return ''
        try:
            if not isinstance(data,str) or len(data)>((min(MAX_PART,budget)+2)//3)*4+4: partial=True;return ''
            raw=base64.b64decode(data+'='*(-len(data)%4),altchars=b'-_',validate=True)
            if len(raw)>min(MAX_PART,budget): partial=True;return ''
            budget-=len(raw); msg=Message();msg['Content-Type']=headers.get('content-type',mime); charset=msg.get_content_charset() or 'utf-8'
            try: text=raw.decode(charset,errors='strict')
            except (UnicodeError,LookupError): text=raw.decode('utf-8',errors='replace');partial=True
            if mime=='text/html':
                if len(text)>200000: partial=True
                risk.extend(indicators(text));return html_text(text)
            return text
        except (ValueError,TypeError): partial=True;return ''
    text=walk(payload); body=clean_body(text)
    if not body.strip():
        body=clean_body(snippet)[:500]; status='snippet' if body.strip() else 'missing'
    else: status='partial' if partial or len(text)>16000 else 'full'
    return {'body':body,'body_status':status,'html_risk':sorted(set(risk)),'attachment_count':attachment_count}
