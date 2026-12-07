"""Local-only neural inference. No email text is transmitted. Scores are not probabilities of correctness."""
from pathlib import Path
import math
import numpy as np
from semantic import SemanticClassifier
from text_processing import normalized_subject, topical_body

# Explicitly distinguish distribution purpose from the content being discussed.
INTENTS={
 'Academic':'an email about coursework, exams, teaching, academic administration or university obligations',
 'Work':'a professional work request, business correspondence or project coordination',
 'Personal':'a direct personal conversation, social arrangement or private correspondence',
 'Finance':'a bill, banking transaction, invoice, financial statement or payment obligation',
 'Shopping':'a completed purchase, order confirmation, shipment, delivery or return',
 'Promotions':'marketing, a discount, a sale, a product offer or an advertisement inviting a purchase',
 'Travel':'a journey booking, transport ticket, itinerary, hotel reservation or travel arrangements',
 'Job and career':'recruitment, an interview, job application, hiring or employment opportunity',
 'Security':'an account security alert, sign-in notification, password reset or email verification code',
 'Newsletter':'a periodic publication or general news digest sent to subscribers',
 'Account onboarding':'a welcome message for a newly registered account, service setup or getting started instructions',
 'Greetings':'a holiday, festival, national celebration or personal greeting',
 'Content and discussions':'a recommended article, forum question, community discussion or published content notification',
 'Other':'a message with a different identifiable purpose outside the listed email categories',
}
EXAMPLES={
 'Security':['Your verification code is 123456. Enter it to confirm your email.','New sign-in to your account. Review recent activity.','आपका सत्यापन कोड है। इसे किसी के साथ साझा न करें।'],
 'Promotions':['Shop our festive collection and save with this limited offer.','Exclusive discount for members, browse our sale.','त्योहारी ऑफर और खरीदारी पर छूट'],
 'Travel':['Your flight booking is confirmed. Passenger itinerary and departure details.','Attached is the train ticket with reservation details.','आपकी यात्रा का टिकट और प्रस्थान समय'],
 'Content and discussions':['Recommended posts from a community: read the latest answer and discussion.','Suggested spaces and articles you might enjoy.','आपके लिए सुझाए गए लेख और चर्चा'],
 'Account onboarding':['Welcome to your new account. Here is how to get started.','Thanks for signing up, complete your profile.'],
 'Greetings':['Wishing you and your family a happy national day.','Happy Diwali and best wishes.','आपको त्योहार की हार्दिक शुभकामनाएं'],
 'Newsletter':['Weekly newsletter: top stories and updates for subscribers.'],
 'Finance':['Your monthly statement is ready. Invoice balance and payment due.'],
 'Shopping':['Order confirmed. Your parcel has shipped and tracking is available.'],
}

def message_text(m):
    return (normalized_subject(m.get('subject',''))+'\n'+topical_body(m.get('body','')))[:10000].strip()

class Embeddings:
    def __init__(self,path,device='cpu'):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch=torch; self.device=device; p=str(Path(path).resolve())
        if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        self.tokenizer=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(p,local_files_only=True,trust_remote_code=False,use_safetensors=True).to(device).eval()
    def encode(self,texts,prefix='query: ',batch=16):
        result=[]
        for i in range(0,len(texts),batch):
            t=self.tokenizer([prefix+x[:10000] for x in texts[i:i+batch]],padding=True,truncation=True,max_length=384,return_tensors='pt')
            t={k:v.to(self.device) for k,v in t.items()}
            with self.torch.inference_mode():
                h=self.model(**t).last_hidden_state; mask=t['attention_mask'].unsqueeze(-1)
                v=(h*mask).sum(1)/mask.sum(1).clamp(min=1)
                v=self.torch.nn.functional.normalize(v,p=2,dim=1)
            result.extend(v.cpu().numpy())
        arr=np.asarray(result,dtype=float)
        if not np.isfinite(arr).all(): raise ValueError('Invalid embedding')
        return arr

class TopicModel:
    def __init__(self,nli,embed):
        self.nli=nli; self.embed=embed; labels=[]; examples=[]
        for c,desc in INTENTS.items():
            for x in [desc]+EXAMPLES.get(c,[]): labels.append(c);examples.append(x)
        self.labels=labels;self.prototypes=embed.encode(examples,'passage: ')
    def predict(self,m):
        text=message_text(m); v=self.embed.encode([text])[0]
        scores={c:-1.0 for c in INTENTS}
        for c,s in zip(self.labels,self.prototypes@v): scores[c]=max(scores[c],float(s))
        return self.nli.predict_descriptions(m.get('subject',''),m.get('body',''),INTENTS),sorted(scores.items(),key=lambda x:-x[1]),v

class PhishingModel:
    """Pretrained externally fine-tuned binary model; score is advisory."""
    def __init__(self,path,device='cpu'):
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        self.torch=torch;self.device=device;p=str(Path(path).resolve())
        self.tokenizer=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(p,local_files_only=True,trust_remote_code=False,use_safetensors=True).to(device).eval()
        if self.model.config.num_labels!=2: raise ValueError('Expected verified binary phishing model: 0=legitimate, 1=phishing')
    def score(self,m):
        # bounded, overlapping windows preserve the subject, no links followed
        words=topical_body(m.get('body','')).split()[:1000]; s=normalized_subject(m.get('subject',''))[:500]
        texts=[s+'\n'+' '.join(words[i:i+200]) for i in range(0,max(1,len(words)),160)][:7]
        t=self.tokenizer(texts,padding=True,truncation=True,max_length=384,return_tensors='pt')
        with self.torch.inference_mode(): p=self.model(**{k:v.to(self.device) for k,v in t.items()}).logits.softmax(1)[:,1].max().item()
        if not math.isfinite(p): raise ValueError('Invalid phishing score')
        return float(p)
