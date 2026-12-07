"""Read-only API adapters; credentials and access tokens are not written to disk."""
import base64
from email.header import decode_header, make_header
from classifier import html_text, clean_body

def decode(s):
    try: return str(make_header(decode_header(s or '')))
    except Exception: return s or ''

def part_text(part):
    if part.get('filename') or any(h.get('name','').lower()=='content-disposition' and 'attachment' in h.get('value','').lower() for h in part.get('headers',[])): return ''
    mime=part.get('mimeType',''); children=part.get('parts',[])
    if children:
        if mime=='multipart/alternative':
            for c in sorted(children,key=lambda p: p.get('mimeType')!='text/plain'):
                t=part_text(c)
                if t.strip(): return t
            return ''
        return '\n'.join(part_text(c) for c in children)
    if mime not in ('text/plain','text/html'): return ''
    data=part.get('body',{}).get('data','')
    if not data: return ''
    try: raw=base64.urlsafe_b64decode(data+'='*(-len(data)%4)).decode('utf-8',errors='replace')
    except (ValueError,TypeError): return ''
    return html_text(raw) if mime=='text/html' else raw

def gmail(credentials,limit,scan_mailguard=False):
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    flow=InstalledAppFlow.from_client_secrets_file(credentials,['https://www.googleapis.com/auth/gmail.readonly'])
    creds=flow.run_local_server(port=0)
    svc=build('gmail','v1',credentials=creds,cache_discovery=False); api=svc.users().messages()
    account=svc.users().getProfile(userId='me').execute()['emailAddress']
    out=[]; page=None; seen=set()
    while len(out)<limit:
        result=api.list(userId='me',labelIds=['INBOX'],maxResults=min(100,limit-len(out)),pageToken=page).execute()
        for item in result.get('messages',[])[:limit-len(out)]:
            msg=api.get(userId='me',id=item['id'],format='full').execute(); p=msg.get('payload',{}); h={x['name'].lower():decode(x['value']) for x in p.get('headers',[])}
            from gmail_mime import extract
            extracted=extract(p,lambda aid: api.attachments().get(userId='me',messageId=msg['id'],id=aid).execute(),msg.get('snippet',''))
            out.append(dict(provider='Gmail',account=account,id=msg['id'],thread=msg.get('threadId',''),subject=h.get('subject',''),sender=h.get('from',''),date=h.get('date',''),gmail_labels=msg.get('labelIds',[]),headers={k:h[k] for k in ('authentication-results','reply-to','list-id','list-unsubscribe') if k in h},**extracted))
            if scan_mailguard:
                from guard_bridge import scan,incomplete,MAX_RAW
                try:
                    if int(msg.get('sizeEstimate',MAX_RAW+1))>MAX_RAW: out[-1]['mailguard']=incomplete('Gmail MIME size estimate exceeds limit or unavailable')
                    else:
                        raw=api.get(userId='me',id=msg['id'],format='raw').execute().get('raw','')
                        out[-1]['mailguard']=scan(base64.urlsafe_b64decode(raw+'='*(-len(raw)%4))) if len(raw)<=MAX_RAW*4//3+4 else incomplete('Encoded MIME exceeds limit')
                except Exception: out[-1]['mailguard']=incomplete('Gmail MIME retrieval failed')
        page=result.get('nextPageToken')
        if not page: break
        if page in seen or len(seen)>=500: raise RuntimeError('Invalid Gmail pagination.')
        seen.add(page)
    return out

def outlook(client_id,limit,scan_mailguard=False):
    import msal, requests
    app=msal.PublicClientApplication(client_id,authority='https://login.microsoftonline.com/common')
    flow=app.initiate_device_flow(scopes=['Mail.Read','User.Read'])
    if 'user_code' not in flow: raise RuntimeError('Microsoft device sign-in could not start; check registration and tenant policy.')
    print(flow['message'],flush=True); token=app.acquire_token_by_device_flow(flow)
    if 'access_token' not in token: raise RuntimeError('Microsoft sign-in failed or was declined.')
    h={'Authorization':'Bearer '+token['access_token'],'Prefer':'outlook.body-content-type="text", IdType="ImmutableId"'}
    base='https://graph.microsoft.com/v1.0'; me=requests.get(base+'/me',headers=h,timeout=30,allow_redirects=False); me.raise_for_status();
    if me.status_code!=200: raise RuntimeError('Unexpected Graph profile response.')
    profile=me.json(); account=profile.get('mail') or profile.get('userPrincipalName') or profile['id']
    url=base+'/me/mailFolders/inbox/messages'; params={'$top':min(limit,100),'$select':'id,conversationId,subject,from,body,receivedDateTime,replyTo'}; out=[]; seen=set()
    while url and len(out)<limit:
        if not url.startswith(base+'/'): raise RuntimeError('Unexpected Microsoft Graph pagination URL.')
        if url in seen or len(seen)>=500: raise RuntimeError('Invalid Graph pagination.')
        seen.add(url)
        res=requests.get(url,headers=h,params=params,timeout=60,allow_redirects=False); res.raise_for_status()
        if res.status_code!=200: raise RuntimeError('Unexpected Graph messages response.')
        data=res.json()
        for m in data.get('value',[])[:limit-len(out)]:
            body=m.get('body') or {}; content=body.get('content',''); content=html_text(content) if body.get('contentType','').lower()=='html' else content
            sender=((m.get('from') or {}).get('emailAddress') or {}).get('address','')
            out.append(dict(provider='Outlook',account=account,id=m['id'],thread=m.get('conversationId',''),subject=m.get('subject',''),sender=sender,body=clean_body(content),date=m.get('receivedDateTime',''),headers={'reply-to':(m.get('replyTo') or [{}])[0].get('emailAddress',{}).get('address','')}))
            if scan_mailguard:
                from guard_bridge import scan,incomplete,MAX_RAW
                from urllib.parse import quote
                try:
                    with requests.get(base+'/me/messages/'+quote(m['id'],safe='')+'/$value',headers=h,timeout=(10,30),stream=True,allow_redirects=False) as mime:
                        mime.raise_for_status()
                        if mime.status_code!=200: raise RuntimeError('Unexpected Graph MIME response.')
                        chunks=bytearray()
                        for chunk in mime.iter_content(chunk_size=65536):
                            chunks.extend(chunk)
                            if len(chunks)>MAX_RAW: break
                        out[-1]['mailguard']=scan(bytes(chunks))
                except Exception: out[-1]['mailguard']=incomplete('Outlook MIME retrieval failed')
        url=data.get('@odata.nextLink'); params=None
    return out
