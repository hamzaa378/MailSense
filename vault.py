"""Authenticated encrypted local SQLite snapshots. No plaintext database on disk.
Exclusive per-vault lock; one app process at a time. Password is never persisted.
"""
import os, sqlite3, getpass, hashlib, tempfile
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
MAGIC=b'MSVAULT05\x00'; MAX_BYTES=256*1024*1024
SCHEMA='CREATE TABLE IF NOT EXISTS messages (provider TEXT, account TEXT, id TEXT, data TEXT NOT NULL, decision TEXT NOT NULL, correction TEXT, PRIMARY KEY(provider,account,id))'

def derive(password,salt):
    return hashlib.scrypt(password.encode('utf-8'),salt=salt,n=2**16,r=8,p=1,maxmem=128*1024*1024,dklen=32)

def lock_file(path):
    f=open(path,'a+b'); f.seek(0,2)
    if not f.tell(): f.write(b'\0'); f.flush()
    f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt; msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl; fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close(); raise RuntimeError('Vault is in use. Close the other MailSense process first.') from None
    return f

class Vault(sqlite3.Connection):
    def save(self):
        raw=self.serialize()
        if len(raw)>MAX_BYTES: raise RuntimeError('Vault size limit exceeded; old snapshot retained.')
        nonce=os.urandom(12); head=MAGIC+self.salt+nonce
        blob=head+AESGCM(self.key).encrypt(nonce,raw,head)
        fd,name=tempfile.mkstemp(prefix='.vault-',suffix='.tmp',dir=self.path.parent)
        try:
            with os.fdopen(fd,'wb') as f: f.write(blob); f.flush(); os.fsync(f.fileno())
            os.replace(name,self.path)
        finally:
            if os.path.exists(name): os.unlink(name)
    def commit(self):
        super().commit()
        if self.total_changes!=self.saved_changes or not self.path.exists():
            self.save(); self.saved_changes=self.total_changes
    def __enter__(self): return self
    def __exit__(self,typ,val,tb):
        try:
            if typ is None: self.commit()
            else: self.rollback()
        finally: self.close()
        return False
    def close(self):
        if getattr(self,'closed',False): return
        self.closed=True
        try: super().close()
        finally:
            self.key=None; self.lock.close()

def connect(directory,password=None):
    directory=Path(directory); directory.mkdir(mode=0o700,parents=True,exist_ok=True)
    path=directory/'mail.vault'; lock=lock_file(directory/'vault.lock'); db=None
    try:
        if (directory/'mail.db').exists(): raise RuntimeError('Legacy plaintext mail.db detected. Use a new MAILSENSE_DATA directory; do not overwrite or delete the old database.')
        existing=path.exists()
        if password is None:
            password=os.environ.get('MAILSENSE_TEST_PASSPHRASE')
            if password is None:
                password=getpass.getpass('MailSense vault passphrase: ')
                if not existing and password!=getpass.getpass('Confirm new vault passphrase: '): raise ValueError('Passphrases differ.')
        if len(password)<12: raise ValueError('Vault passphrase must be at least 12 characters.')
        if existing:
            if path.stat().st_size>MAX_BYTES+128: raise ValueError('Vault too large.')
            blob=path.read_bytes(); n=len(MAGIC)
            if len(blob)<n+16+12+16 or not blob.startswith(MAGIC): raise ValueError('Invalid vault format.')
            salt=blob[n:n+16]; nonce=blob[n+16:n+28]; key=derive(password,salt)
            try: raw=AESGCM(key).decrypt(nonce,blob[n+28:],blob[:n+28])
            except InvalidTag: raise ValueError('Wrong passphrase or damaged vault; no changes made.') from None
        else: salt=os.urandom(16); key=derive(password,salt)
        db=sqlite3.connect(':memory:',factory=Vault); db.path=path; db.salt=salt; db.key=key; db.lock=lock; db.closed=False; db.saved_changes=0
        db.row_factory=sqlite3.Row
        if existing: db.deserialize(raw)
        db.execute('PRAGMA temp_store=MEMORY'); db.execute(SCHEMA); db.commit()
        return db
    except BaseException:
        if db is not None: db.close()
        else: lock.close()
        raise
