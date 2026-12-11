"""Prepare a Spanish real-email benchmark from manually downloaded SpaPhish v5.
No training or tuning; no execution of downloaded messages. CSV only, no archive extraction.
"""
import argparse,csv,json,hashlib,datetime as dt
from pathlib import Path
from collections import Counter
from data_v011a import record,audit,temporal
from evaluate_v011a import overlap
from acquire_v09 import digest
from research_v10 import atomic_json

def read_spaphish(path):
    required={'subject','body','label','date'}
    csv.field_size_limit(20_000_000)
    with open(path,encoding='utf-8-sig',newline='') as f:
        candidates=[]
        for delimiter in (',',';'):
            f.seek(0);header=next(csv.reader(f,delimiter=delimiter),[])
            names=[x.strip().casefold() for x in header]
            if required<=set(names) and len(names)==len(set(names)):
                candidates.append(delimiter)
        if len(candidates)!=1:raise ValueError('Expected unambiguous comma or semicolon SpaPhish CSV with subject,body,label,date')
        f.seek(0);rd=csv.DictReader(f,delimiter=candidates[0]);names={x.strip().casefold():x for x in rd.fieldnames}
        for x in rd:
            if None in x or any(v is None for v in x.values()):raise ValueError(f'Malformed SpaPhish row at line {rd.line_num}')
            r={k:x[v] for k,v in names.items()};label=r['label'].strip()
            if label not in ('0','1'):raise ValueError('Unexpected SpaPhish label')
            raw=r['date'].strip();date=''
            if raw:
                for fmt in ('%Y-%m-%d','%d/%m/%Y'):
                    try:date=dt.datetime.strptime(raw,fmt).date().isoformat();break
                    except ValueError:pass
                if not date:
                    try:date=dt.date.fromisoformat(raw[:10]).isoformat()
                    except ValueError:pass
            try:yield record('spaphish_v5','human_annotated',r['subject'],r['body'],security='phishing' if label=='1' else 'legitimate',lang='es',date=date)
            except ValueError:continue

def prepare(path,reference,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);rows,stats=audit(read_spaphish(path));csvpath=out/'external_candidate.csv'
    # Match overlap() minimum text length, recording exclusions rather than failing the corpus.
    short=sum(len(r['text'][:10000].strip())<20 for r in rows)
    rows=[r for r in rows if len(r['text'][:10000].strip())>=20]
    with csvpath.open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['text','label','source']);wr.writeheader();wr.writerows({'text':r['text'],'label':r['security'],'source':r['source']} for r in rows)
    screened,report=overlap(reference,csvpath);hashes={r['text'] for r in screened};keep=[r for r in rows if r['text'][:10000].strip() in hashes];atomic_json(out/'screened.json',screened)
    report.update({'source_doi':'10.17632/hz2d6gz7pc.5','source_sha256':digest(Path(path)),'reference_sha256':digest(Path(reference)),'screened_sha256':digest(out/'screened.json'),'audit':stats,'short_text_excluded_after_audit':short,'temporal_candidate':{k:len(v) if isinstance(v,list) else v for k,v in temporal(keep,'2024-01-01').items()},'note':'Candidate external Spanish benchmark only. No generic spam class. Source-level independence and near-duplicate overlap not proven; do not train or select thresholds on this benchmark.'});atomic_json(out/'report.json',report);print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args();prepare(a.csv,a.reference,a.output)
if __name__=='__main__':main()
