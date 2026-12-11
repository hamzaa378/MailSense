"""CPU-only E5 acceleration experiment. Never changes production encoder or caches."""
import io,time,statistics
from pathlib import Path
import numpy as np
from acquire_v09 import verify,digest

def compare(reference,candidate):
    a=np.asarray(reference,dtype=float);b=np.asarray(candidate,dtype=float)
    if a.shape!=b.shape or a.ndim!=2 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid acceleration output')
    den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    if (den<=0).any():raise ValueError('Zero vector')
    cs=np.sum(a*b,axis=1)/den;return {'mean_cosine':float(cs.mean()),'minimum_cosine':float(cs.min()),'max_abs_error':float(np.max(abs(a-b))),'numerical_gate':bool(cs.min()>=.99)}

def quantize(model):
    import torch
    return torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8,inplace=False).eval()

def timed(fn,repeats=3):
    fn();samples=[]
    for _ in range(repeats):
        start=time.perf_counter();result=fn();samples.append(time.perf_counter()-start)
    return result,float(statistics.median(samples))

def benchmark(embedding,out,onnx=False):
    import torch
    from models_v09 import Embeddings
    from generalize_v011c import CHALLENGE
    verify(embedding,'embedding');out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Challenge format is (topic, language, subject, body).
    texts=[r[2]+'\n'+r[3] for r in CHALLENGE][:16]
    enc=Embeddings(embedding,'cpu');original=enc.model
    ref,base_time=timed(lambda:enc.encode(texts));result={'status':'COMPLETE','examples':len(texts),'float_seconds_median':base_time,'weights_sha256':digest(Path(embedding)/'model.safetensors'),'note':'Authored examples only; latency and numerical similarity, not classification validation. No cache or production model replacement.'}
    def size(model):
        buf=io.BytesIO();torch.save(model.state_dict(),buf);return buf.tell()
    result['float_state_bytes']=size(original)
    try:
        enc.model=quantize(original);q,qt=timed(lambda:enc.encode(texts));result['int8']={**compare(ref,q),'seconds_median':qt,'speedup':base_time/max(qt,1e-9),'state_bytes':size(enc.model),'status':'COMPLETE'}
    except (RuntimeError,AttributeError,NotImplementedError,TypeError,ValueError,ImportError) as e:result['int8']={'status':'UNAVAILABLE','error_type':type(e).__name__}
    finally:enc.model=original
    if onnx:
        try:
            import onnxruntime as ort
            import onnx as _onnx
        except ImportError:result['onnx']={'status':'SKIPPED: install optional onnx and onnxruntime CPU packages'};return result
        class Pooled(torch.nn.Module):
            def __init__(self,m):super().__init__();self.m=m
            def forward(self,input_ids,attention_mask):
                h=self.m(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state;mask=attention_mask.unsqueeze(-1);return torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1).clamp(min=1),p=2,dim=1)
        tokens=enc.tokenizer(['query: '+t[:10000] for t in texts],padding=True,truncation=True,max_length=384,return_tensors='pt');path=out/'e5_float.onnx'
        try:
            model=Pooled(original).eval();torch.onnx.export(model,(tokens['input_ids'],tokens['attention_mask']),str(path),input_names=['input_ids','attention_mask'],output_names=['embedding'],dynamic_axes={'input_ids':{0:'batch',1:'sequence'},'attention_mask':{0:'batch',1:'sequence'},'embedding':{0:'batch'}},opset_version=17,dynamo=False)
            opts=ort.SessionOptions();opts.intra_op_num_threads=torch.get_num_threads();opts.inter_op_num_threads=1;session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider']);inputs={k:tokens[k].numpy() for k in ('input_ids','attention_mask')};o,ot=timed(lambda:session.run(['embedding'],inputs)[0]);result['onnx']={**compare(ref,o),'status':'COMPLETE','seconds_median':ot,'providers':session.get_providers(),'file_bytes':path.stat().st_size,'sha256':digest(path),'note':'Single batch ORT timing excludes tokenization; not directly comparable with end-to-end float timing.'}
        except Exception as e:result['onnx']={'status':'UNAVAILABLE','error_type':type(e).__name__}
    return result
