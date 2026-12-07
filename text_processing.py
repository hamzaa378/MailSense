"""Bounded, offline text normalization. Never fetches external content."""
import re, unicodedata
from html.parser import HTMLParser

class TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True); self.parts=[]; self.hidden=[]
    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs)
        if self.hidden:
            if tag not in ('area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'): self.hidden.append(tag)
            return
        if tag in ('script','style','head','blockquote','template','noscript') or 'hidden' in attrs or re.search(r'display\s*:\s*none|visibility\s*:\s*hidden',attrs.get('style') or '',re.I) or ('gmail_quote' in (attrs.get('class') or '').split()):
            if tag not in ('br','img','input','hr','meta','link'): self.hidden.append(tag)
        elif not self.hidden and tag in ('p','div','br','li','tr','td','hr'): self.parts.append('\n')
    def handle_endtag(self, tag):
        if self.hidden and tag in self.hidden:
            while self.hidden.pop()!=tag: pass
        elif not self.hidden and tag in ('p','div','li','tr','td'): self.parts.append('\n')
    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs); self.handle_endtag(tag)
    def handle_data(self, data):
        if not self.hidden: self.parts.append(data)

def html_text(s):
    p=TextParser(); p.feed((s or '')[:200000]); p.close(); return ''.join(p.parts)

def normalize(s):
    s=unicodedata.normalize('NFKC',s or '')
    s=''.join(c for c in s if unicodedata.category(c)!='Cf')
    return s.replace('\r\n','\n').replace('\r','\n').replace('’',"'").replace('–','-').replace('—','-')

QUOTE=re.compile(r'^\s*(?:On .+ wrote:|[- ]*Original Message[- ]*|[- ]*Forwarded message[- ]*|_{5,})\s*$',re.I)
FOOTER=re.compile(r'^\s*(?:unsubscribe|manage (?:email |subscription )?preferences|view (?:this email )?in (?:your )?browser|privacy policy|all rights reserved)\b',re.I)

def clean_body(s):
    lines=normalize((s or '')[:50000]).splitlines(); out=[]
    for i,line in enumerate(lines):
        if QUOTE.match(line): break
        if re.match(r'^\s*From:',line,re.I) and sum(bool(re.match(r'^\s*(?:Sent|To|Subject|Date):',v,re.I)) for v in lines[i+1:i+6])>=2: break
        if not line.lstrip().startswith('>'): out.append(line)
    return '\n'.join(out)[:16000]

def topical_body(s):
    # Remove isolated boilerplate lines, not legitimate narrative containing those words.
    return '\n'.join(line for line in clean_body(s).splitlines() if not (FOOTER.match(line) and len(line)<180))

def normalized_subject(s):
    return re.sub(r'^(?:(?:re|fw|fwd|aw|wg)\s*:\s*)+', '',normalize((s or '')[:500]),flags=re.I).strip()
