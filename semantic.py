"""Optional offline NLI transformer. Raw entailment scores are NOT calibrated."""
from pathlib import Path
import math
from learning import LABELS, model_text
DESCRIPTIONS={'Academic':'education, university coursework or academic administration','Work':'professional work or project communication','Personal':'personal relationships or social arrangements','Finance':'financial accounts, billing or payments','Shopping':'purchase orders, delivery or returns','Promotions':'advertising, sales or promotional offers','Travel':'travel arrangements or accommodation','Job and career':'recruitment, job applications or employment opportunities','Security':'account security or authentication notifications','Newsletter':'a periodic newsletter or digest','Other':'a different topic not covered by the other categories'}

class SemanticClassifier:
    def __init__(self, model_path, device='cpu'):
        p=Path(model_path).expanduser().resolve()
        if not p.is_dir() or not (p/'config.json').is_file(): raise ValueError('Provide a local NLI model directory containing config.json')
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        self.torch=torch; self.device=device
        self.tokenizer=AutoTokenizer.from_pretrained(str(p),local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(str(p),local_files_only=True,trust_remote_code=False,use_safetensors=True).to(device).eval()
        mapping={str(k).lower():int(v) for k,v in self.model.config.label2id.items()}
        negative=mapping.get('contradiction',mapping.get('not_entailment'))
        if 'entailment' not in mapping or negative is None or negative==mapping['entailment']: raise ValueError('Model must expose entailment and contradiction or not_entailment labels')
        self.entail=mapping['entailment']; self.contra=negative
    def predict(self,subject,body):
        return self.predict_descriptions(subject,body,{c:DESCRIPTIONS[c] for c in LABELS})
    def predict_descriptions(self,subject,body,descriptions):
        labels=list(descriptions)
        text=model_text(subject,body)
        if not text: return []
        # Evaluate bounded overlapping windows, including the subject in each.
        words=text.split(); windows=[' '.join(words[i:i+160]) for i in range(0,min(len(words),640),120)][:6]
        subject_prefix=model_text(subject,'')[:400]
        hypotheses=[f'This email is about {descriptions[c]}.' for c in labels]
        scores={c:0.0 for c in labels}
        for window in windows:
            encoded=self.tokenizer([subject_prefix+' '+window]*len(labels),hypotheses,padding=True,truncation='only_first',max_length=min(384,int(getattr(self.model.config,'max_position_embeddings',384))),return_tensors='pt')
            with self.torch.inference_mode():
                logits=self.model(**{k:v.to(self.device) for k,v in encoded.items()}).logits
                prob=logits[:,[self.contra,self.entail]].softmax(dim=1)[:,1].cpu().tolist()
            for c,v in zip(labels,prob):
                if not math.isfinite(v): raise ValueError('Non-finite semantic score')
                scores[c]=max(scores[c],v)
        return sorted(scores.items(),key=lambda x:-x[1])[:3]
