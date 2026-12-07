"""Subprocess boundary for optional upstream MailGuard. No SMTP, no network, no execution of attachments."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'/'mailguard'))

def main():
    raw=sys.stdin.buffer.read(12*1024*1024+1)
    if len(raw)>12*1024*1024: raise ValueError('MIME limit exceeded')
    from mailguard.inventory import inventory
    import re,unicodedata
    defects,parts=inventory(raw)
    basic=[]
    from email import policy as ep
    from email.parser import BytesParser
    from html_security import indicators
    msg=BytesParser(policy=ep.default).parsebytes(raw)
    for part in msg.walk():
        if part.get_content_type()=='text/html' and part.get_content_disposition()!='attachment':
            try: basic.extend(indicators(part.get_content()))
            except Exception: basic.append('HTML link inspection incomplete')
    if defects or any(p.defects for p in parts): basic.append('Malformed or conflicting MIME structure')
    if len(parts)>200: basic.append('MIME part count exceeds local limit')
    for p in parts[:200]:
        if p.is_body: continue
        name=p.filename
        if not name or '/' in name or '\\' in name or any(unicodedata.category(c) in ('Cc','Cf') for c in name): basic.append('Unsafe attachment filename')
        if re.search(r'\.(exe|scr|bat|cmd|js|vbs|ps1|msi|lnk|com|hta|dll)$',name,re.I): basic.append('Potentially executable attachment extension')
        if p.data.startswith((b'MZ',b'\x7fELF',b'#!')): basic.append('Potential executable or script content')
    try:
        from mailguard.engine import evaluate
        from mailguard.policy import Policy
        d=evaluate(raw,Policy.load(ROOT/'vendor'/'mailguard'/'Policy.yaml'))
    except Exception as exc:
        print(json.dumps({'status':'partial','verdict':None,'reasons':sorted(set(basic))+['Full MailGuard unavailable: '+type(exc).__name__],'parts':len(parts)})); return
    # Do not return filenames, content excerpts, URLs, raw bytes or native parser details.
    def all_parts(parts):
        for p in parts:
            yield p
            yield from all_parts(p.members)
    codes=sorted({p.rule for p in all_parts(d.parts) if p.rule and p.verdict!='allow'})
    print(json.dumps({'status':'incomplete' if d.smtp_code==451 or d.deciding_rule=='R00' or 'R00' in codes else 'complete','verdict':d.verdict,'rules':codes,'reasons':sorted(set(basic)),'parts':len(parts)}))
if __name__=='__main__': main()
