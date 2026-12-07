"""Offline indicators, not authentication or a phishing verdict."""
import re,ipaddress,unicodedata
from email.utils import parseaddr
from urllib.parse import urlsplit


def domain(address):
    a=parseaddr(address or '')[1].rsplit('@',1)
    if len(a)!=2: return ''
    try: return a[1].rstrip('.').encode('idna').decode('ascii').lower()
    except UnicodeError: return ''


def indicators(subject,body,sender,headers=None):
    out=[]; text=(subject or '')+'\n'+(body or '')
    d=domain(sender)
    if any(x.startswith('xn--') for x in d.split('.')): out.append('Internationalized sender domain; check visually')
    if any(unicodedata.category(c)=='Cf' for c in (sender or '')): out.append('Invisible formatting in sender')
    for url in re.findall(r'https?://[^\s<>"\']+',text,re.I)[:100]:
        try:
            u=urlsplit(url.rstrip('.,);]')); host=u.hostname or ''
            if u.username is not None: out.append('URL contains user information before host')
            try: ipaddress.ip_address(host); out.append('URL uses IP address instead of domain')
            except ValueError: pass
            if any(x.startswith('xn--') for x in host.encode('idna').decode('ascii').lower().split('.')): out.append('Internationalized link domain; check visually')
        except (ValueError,UnicodeError): out.append('Malformed URL')
    # Recognizable lookalikes are an advisory only; no generic substring brand check.
    known=('paypal.com','microsoft.com','google.com','outlook.com','apple.com','amazon.com')
    for brand in known:
        if not d or d==brand or d.endswith('.'+brand): continue
        if d.translate(str.maketrans({'0':'o','1':'l','5':'s','3':'e'}))==brand or d.startswith(brand+'.'):
            out.append('Sender resembles a known domain; verify independently'); break
    return list(dict.fromkeys(out))
