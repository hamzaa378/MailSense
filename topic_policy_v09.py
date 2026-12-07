"""Calibration study on frozen, manually confirmed predictions, grouped by sender domain.
No automatic deployment. Small or incomplete datasets fail closed.
"""
import json,math
from collections import Counter
from email.utils import parseaddr
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from train_v09 import upper_error_bound

def study(rows):
    data=[]
    for r in rows:
        if r['provider']!='Gmail' or not r['correction']:continue
        d=json.loads(r['decision']);f=d.get('v09',{}).get('initial',{}); features=f.get('features');cat=f.get('candidate')
        if not features or not cat or len(features)!=4 or not all(math.isfinite(x) for x in features):continue
        m=json.loads(r['data']);sender=parseaddr(m.get('sender',''))[1];domain=sender.rsplit('@',1)[-1].casefold() if '@' in sender else ''
        if not domain:continue
        data.append((features,cat,int(cat==r['correction']),domain))
    groups=[x[3] for x in data];n=len(data)
    if n<150 or len(set(groups))<12:return {'status':'NOT READY','confirmed_frozen_examples':n,'domains':len(set(groups)),'note':'Require at least 150 frozen confirmed candidates and 12 sender domains to attempt a study; much more for per-category precision certification.'}
    X=np.asarray([x[0] for x in data]);y=np.asarray([x[2] for x in data]);cats=np.asarray([x[1] for x in data]);idx=np.arange(n);g=np.asarray(groups)
    a,rest=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=42).split(X,y,g));b0,c0=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=43).split(X[rest],y[rest],g[rest]));b,c=rest[b0],rest[c0]
    if min(len(a),len(b),len(c))<20 or len(set(y[a]))<2:return {'status':'NOT READY','note':'Grouped partitions too small or calibration training lacks both correct and incorrect predictions.'}
    cal=LogisticRegression().fit(X[a],y[a]);policy=cal.predict_proba(X[b])[:,1];test=cal.predict_proba(X[c])[:,1];out={}
    for cat in sorted(set(cats)):
        candidates=[]
        for threshold in [.5,.6,.7,.8,.85,.9,.95,.98,.99]:
            take=(cats[b]==cat)&(policy>=threshold);nsel=int(take.sum());err=int((1-y[b][take]).sum());bound=upper_error_bound(err,nsel)
            if nsel and bound<=.02:candidates.append((nsel,threshold))
        if not candidates:out[cat]={'status':'insufficient policy evidence'};continue
        _,t=max(candidates,key=lambda x:(x[0],x[1]));take=(cats[c]==cat)&(test>=t);nsel=int(take.sum());err=int((1-y[c][take]).sum());bound=upper_error_bound(err,nsel);out[cat]={'threshold':t,'test_accepted':nsel,'test_errors':err,'test_error_upper_95':bound,'status':'held-out bound passed' if bound<=.02 else 'not validated'}
    return {'status':'RESEARCH ONLY','partitions':{'calibration_fit':len(a),'policy':len(b),'test':len(c)},'brier':float(brier_score_loss(y[c],test)),'category_thresholds':out,'note':'Sender-domain split on reviewed subset; may be biased and related templates across domains may remain. No runtime policy changes.'}
