"""Explicit public-only download. Pinned revision at acquisition, LFS hashes checked when available."""
import argparse, hashlib, json
from pathlib import Path
MODELS={'nli':'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli','embedding':'intfloat/multilingual-e5-small','phishing':'Project-Bastion/phishing-email-classifier'}
DATA='locuoco/the-biggest-spam-ham-phish-email-dataset-300000'
FILES=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','spm.model','sentencepiece.bpe.model','vocab.json','merges.txt','vocab.txt','README.md']
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(folder,key):
    folder=Path(folder);record=json.loads((folder/'PROVENANCE.json').read_text(encoding='utf-8'))
    if record.get('repo')!=MODELS[key] or not record.get('revision'):raise ValueError('Model provenance mismatch: '+key)
    for name in ('model.safetensors','config.json','tokenizer_config.json'):
        if name not in record['files']:raise ValueError('Missing model manifest entry: '+name)
    for name,meta in record['files'].items():
        if name not in FILES or digest(folder/name)!=meta['sha256']:raise ValueError('Model integrity mismatch: '+name)
    return True

def acquire(root,keys):
    from huggingface_hub import HfApi,snapshot_download
    api=HfApi();root=Path(root);root.mkdir(parents=True,exist_ok=True)
    for key in keys:
        dataset=key=='dataset';repo=DATA if dataset else MODELS[key]; kind='dataset' if dataset else 'model'
        info=api.repo_info(repo,repo_type=kind,files_metadata=True); revision=info.sha
        allowed=['df.csv','README.md'] if dataset else FILES
        folder=root/key; folder.mkdir(exist_ok=True)
        snapshot_download(repo,repo_type=kind,revision=revision,local_dir=str(folder),allow_patterns=allowed)
        required=['df.csv'] if dataset else ['config.json','model.safetensors','tokenizer_config.json']
        for name in required:
            if not (folder/name).is_file(): raise RuntimeError(f'{key}: missing {name}')
        hashes={}
        for entry in info.siblings:
            name=entry.rfilename
            if name not in allowed or not (folder/name).is_file():continue
            actual=digest(folder/name);expected=getattr(entry.lfs,'sha256',None) if entry.lfs else None
            if expected and actual!=expected: raise RuntimeError(f'{key}: hash mismatch {name}')
            hashes[name]={'sha256':actual,'upstream_lfs_verified':bool(expected)}
        (folder/'PROVENANCE.json').write_text(json.dumps({'repo':repo,'revision':revision,'files':hashes},indent=2),encoding='utf-8')
        print(key,revision,'DOWNLOAD COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--dataset',action='store_true');p.add_argument('--dataset-only',action='store_true');a=p.parse_args()
    acquire(a.root,['dataset'] if a.dataset_only else list(MODELS)+(['dataset'] if a.dataset else []))
