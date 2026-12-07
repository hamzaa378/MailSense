"""Actual offline neural smoke tests after model acquisition; no mailbox or vault accessed."""
import argparse,json,time,math
from pathlib import Path
from acquire_v09 import verify
from models_v09 import TopicModel,SemanticClassifier,Embeddings,PhishingModel
from decision_pipeline import decide
from intelligence_v09 import evaluate_message

def main():
    p=argparse.ArgumentParser();p.add_argument('--models',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();root=Path(a.models)
    for name in ('nli','embedding','phishing'): verify(root/name,name)
    model=TopicModel(SemanticClassifier(root/'nli',a.device),Embeddings(root/'embedding',a.device));phish=PhishingModel(root/'phishing',a.device)
    fixtures=[('verification','Verify your email','Enter the verification code sent to you. Never share it.','Security'),('promotion','Seasonal sale','Browse our latest collection and discounts.','Promotions'),('hindi','यात्रा टिकट','आपका ट्रेन टिकट बुक हो गया है। प्रस्थान समय देखें।','Travel'),('community','Recommended articles','Read new answers and discussions in your community.','Content and discussions'),('legitimate','Project meeting','Please review the document before tomorrow.','Work'),('suspicious','Account notice','Your account will be suspended. Please send your password now.','Security')]
    report=[]
    for i,(name,s,b,y) in enumerate(fixtures):
        m=dict(provider='Gmail',account='synthetic',id=str(i),thread=str(i),subject=s,body=b,sender='fixture@example.invalid',headers={},body_status='full',gmail_labels=[])
        t=time.monotonic();d=evaluate_message(m,decide(m),model,phish);v=d['v09'];assert len(v['nli'])>=2 and len(v['embeddings'])>=2;assert math.isfinite(d['context_nlp']['pretrained_phishing_score']);report.append(dict(fixture=name,expected=y,decision=d['category'],nli=v['nli'],embedding=v['embeddings'],priority=d['context_nlp']['priority'],risk=d['context_nlp']['scam_tier'],phishing_score=d['context_nlp']['pretrained_phishing_score'],seconds=round(time.monotonic()-t,3)))
    print(json.dumps({'status':'NEURAL INFERENCE PASS','scope':'Six handcrafted smoke examples; not independent accuracy','fixtures':report},indent=2))
if __name__=='__main__':main()
