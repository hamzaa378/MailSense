"""Offline HTML link indicators. Does not fetch links or render content."""
import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

class Links(HTMLParser):
    def __init__(self): super().__init__(convert_charrefs=True); self.active=None; self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a' and len(self.links)<100: self.active=[dict(attrs).get('href','') or '',[]]
    def handle_data(self,data):
        if self.active and len(self.active[1])<50: self.active[1].append(data[:300])
    def handle_endtag(self,tag):
        if tag=='a' and self.active: self.links.append((self.active[0],''.join(self.active[1]).strip())); self.active=None

def host(s):
    try: return (urlsplit(s).hostname or '').rstrip('.').encode('idna').decode('ascii').lower()
    except (ValueError,UnicodeError): return ''

def indicators(html):
    p=Links(); p.feed(html[:200000]); p.close(); out=[]
    for href,label in p.links:
        if re.match(r'\s*(?:javascript|data|vbscript):',href,re.I): out.append('HTML link uses active or embedded content scheme')
        if re.fullmatch(r'https?://[^\s]+',label,re.I) and re.match(r'https?://',href,re.I):
            a,b=host(label),host(href)
            if a and b and a!=b: out.append('Displayed URL host differs from actual HTML link host (may be legitimate)')
    return sorted(set(out))
