"""Advisory open-set intent research, frozen v0.11b audit and local Gmail replay.
Authored prototypes and challenge examples are synthetic, not independent real mail.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from models_v09 import Embeddings,INTENTS,EXAMPLES,message_text
from shadow_v011b import load_local,prototype
from research_v011b import predict
from context_nlp import analyze
from decision_pipeline import decide
from acquire_v09 import verify,digest
from research_v10 import atomic_json

# Separate from the challenge phrases. Distribution intent, not incidental vocabulary.
EXTRA={
 'Academic':['Registrar notice about examination timetable and course registration','Instructor communicates coursework grading or an assignment','विश्वविद्यालय की कक्षा और परीक्षा संबंधी सूचना'],
 'Work':['Colleague requests project review or coordinates deliverables','Internal professional correspondence about ongoing tasks'],
 'Personal':['Private message from a friend or family member about daily life','A personal conversation not broadcast to subscribers'],
 'Finance':['Bank statement or invoice with a balance and payment record','A financial account transaction confirmation'],
 'Shopping':['Merchant confirms a purchase or provides parcel delivery status','Return authorization or refund for a specific order','आपके ऑर्डर की डिलीवरी और ट्रैकिंग की सूचना'],
 'Promotions':['Retailer advertises a discount before any purchase','Marketing message inviting the recipient to browse a sale'],
 'Travel':['Reservation or itinerary for a journey already arranged','Transport schedule or accommodation booking confirmation'],
 'Job and career':['Recruiter invites applicant to interview for a vacancy','Employment application outcome or job opportunity'],
 'Security':['Service reports account access, authentication, or verification','One-time authentication passcode, security event or password recovery','Aviso de acceso a la cuenta y código de autenticación'],
 'Newsletter':['Recurring digest sent to subscribers as an editorial publication','Weekly roundup of news items and updates'],
 'Account onboarding':['Newly created service account welcome and setup guidance','Registration completed and instructions for configuring a profile','नए खाते में आपका स्वागत है, प्रोफ़ाइल सेट करें'],
 'Greetings':['Seasonal good wishes without a request or advertisement','Holiday congratulations sent as a greeting'],
 'Content and discussions':['Community question, answer, comment or recommended article notification','Forum participation or suggested reading rather than direct correspondence','नया सवाल, जवाब या चर्चा पढ़ने का सुझाव'],
 'Events and invitations':['Invitation to register for a scheduled meeting or conference','Social event invitation with location and attendance details'],
 'Customer support':['Support agent responds to an existing service case or complaint','Help desk troubleshooting or ticket resolution'],
 'Other':['Administrative information with no clear topic among the named categories','Miscellaneous notice that does not express a recognizable intent'],
}
# Authored test-only examples; not generated from user messages or used for tuning.
CHALLENGE=[
 ('Academic','en','Semester registration','The registrar will open module enrolment next Monday.'),('Academic','hi','परीक्षा सूचना','सत्र की अंतिम परीक्षा का कार्यक्रम छात्र पोर्टल पर उपलब्ध है।'),
 ('Work','en','Design review','Could you send your comments on the draft specification before our team call?'),('Work','es','Proyecto interno','Necesitamos revisar el presupuesto del proyecto con el equipo el martes.'),
 ('Personal','en','Weekend plans','I found the photographs from our picnic. Shall we meet at my place?'),('Personal','hi','घर की खबर','माँ ने कहा कि इस रविवार को साथ खाना खाएँ।'),
 ('Finance','en','Statement available','The monthly balance for your savings account is now available.'),('Finance','es','Factura mensual','El recibo del servicio eléctrico indica el importe pendiente.'),
 ('Shopping','en','Parcel delivered','Your purchased headphones have arrived at the pickup counter.'),('Shopping','hi','सामान पहुँच गया','आपकी खरीदी हुई किताबें संग्रह केंद्र पर पहुँच गई हैं।'),
 ('Promotions','en','Members sale','Discover reduced prices on selected furniture this week.'),('Promotions','es','Oferta de verano','Aprovecha descuentos en nuestra colección de ropa.'),
 ('Travel','en','Boarding information','Your booked ferry departs from pier three at nine tomorrow.'),('Travel','hi','आरक्षण विवरण','आपके होटल का कमरा शुक्रवार से आरक्षित है।'),
 ('Job and career','en','Application update','We would like to schedule an interview for the analyst position.'),('Job and career','es','Vacante','El equipo de selección desea entrevistarle para el puesto.'),
 ('Security','en','Account access','A browser you have not used before accessed your account.'),('Security','hi','खाते की सुरक्षा','आपके खाते में एक अपरिचित उपकरण से प्रवेश हुआ है।'),
 ('Newsletter','en','Friday bulletin','Here is this edition of our subscribed science digest with the week’s headlines.'),('Newsletter','es','Boletín mensual','Este mes compartimos noticias y novedades para nuestros suscriptores.'),
 ('Account onboarding','en','Registration finished','Your membership is active. Add a profile picture to complete setup.'),('Account onboarding','es','Primeros pasos','Tu registro ha terminado. Personaliza las preferencias de tu cuenta.'),
 ('Greetings','en','Happy holidays','May the coming year bring you and your family joy.'),('Greetings','hi','शुभकामनाएँ','आपको और आपके परिवार को नए वर्ष की शुभकामनाएँ।'),
 ('Content and discussions','en','New answer posted','A member replied to the question you follow in the gardening forum.'),('Content and discussions','hi','नई टिप्पणी','आप जिस मंच पर चर्चा पढ़ते हैं वहाँ एक नया उत्तर आया है।'),
 ('Events and invitations','en','Conference invitation','Join us for the public lecture on Thursday; reserve your seat.'),('Events and invitations','es','Invitación','Confirme su asistencia a la ceremonia del viernes.'),
 ('Customer support','en','Case resolved','Our technician has fixed the connection issue described in your ticket.'),('Customer support','es','Caso cerrado','El servicio técnico ha solucionado el problema que notificó.'),
 ('Other','en','Index notice','The document numbering convention has been revised; no other detail is supplied.'),('Other','es','Aviso sin asunto','Se ha modificado una referencia administrativa sin más información.'),
]

def bank(embed):
    labels=list(EXTRA);desc={**INTENTS,'Events and invitations':'a scheduled event invitation or meeting request','Customer support':'a customer support interaction or service ticket'};vectors=[]
    for label in labels:
        v=embed.encode([desc[label],*EXTRA[label],*EXAMPLES.get(label,[])],'passage: ');center=v.mean(0);norm=np.linalg.norm(center)
        if not np.isfinite(norm) or norm<=0:raise ValueError('Invalid prototype')
        vectors.append(center/norm)
    return labels,np.asarray(vectors)

def rank(v,labels,centers):
    s=centers@v;ix=np.argsort(-s,kind='stable');return labels[ix[0]],float(s[ix[0]]),float(s[ix[0]]-s[ix[1]])

def route(m,stored,top,score,margin,suggestions,supported,ctx):
    # fixed experimental floor and margin, never learned on Gmail or challenge;
    # no model-generated claim is promoted to a production label.
    full=m.get('body_status')=='full' and bool(message_text(m));reason='agreement' if top in suggestions else 'prototype only' if top not in supported else 'model disagreement'
    if not full:return 'Uncertain','Incomplete evidence',ctx['priority']
    if top=='Other' or score<.78 or margin<.015:return 'Uncertain','Open-set abstention',ctx['priority']
    if top in supported and top not in suggestions:return 'Uncertain','Model disagreement',ctx['priority']
    return top,reason,ctx['priority']

def challenge(embed,bundle,labels,centers):
    old_names,old_vec=prototype(embed);texts=[s+'\n'+b for t,l,s,b in CHALLENGE];v=embed.encode(texts);out=Counter();by=Counter();per={}
    for i,(target,lang,s,b) in enumerate(CHALLENGE):
        old=old_names[int(np.argmax(old_vec@v[i]))];top,score,margin=rank(v[i],labels,centers);by[lang]+=1;out['old_correct']+=old==target;out['centroid_correct']+=top==target;out['centroid_abstained_fixed_margin']+=score<.78 or margin<.015 or top=='Other';per.setdefault(lang,Counter());per[lang]['old_correct']+=old==target;per[lang]['centroid_correct']+=top==target
    return {'examples':len(CHALLENGE),'language_counts':dict(by),'results':dict(out),'by_language':{k:dict(x) for k,x in per.items()},'note':'Authored diagnostic examples; not an independent dataset, not used to select thresholds.'}

def replay(rows,bundle,embed,labels,centers):
    counts=Counter();topics=Counter();reasons=Counter();priority=Counter();transitions=Counter();security=Counter();model_priority=Counter();topic=bundle['tasks']['topic']
    for r in rows:
        if r['provider']!='Gmail':continue
        m=json.loads(r['data']);d=json.loads(r['decision']);text=message_text(m);v=embed.encode([text]);p=predict(topic,[text],v)[0];sug=[l for l,s,t in zip(topic['labels'],p,topic['thresholds']) if s>=t];top,score,margin=rank(v[0],labels,centers);ctx=analyze(m,decide(m));old=d.get('category','Unknown');new,reason,pr=route(m,old,top,score,margin,sug,topic['labels'],ctx)
        counts['gmail']+=1;counts['advisory_suggestions']+=new!='Uncertain';counts['unsupported_advisory']+=new!='Uncertain' and new not in topic['labels'];counts['stored_classified']+=old not in ('Unknown','Needs review');topics[new]+=1;reasons[reason]+=1;priority[pr]+=1;security[ctx['scam_tier']]+=1;transitions[old+' -> '+new]+=1
        if 'importance' in bundle['tasks']:
            q=bundle['tasks']['importance'];a=predict(q,[text],v)[0];model_priority[q['labels'][int(a.argmax())]]+=1
    return {'counts':dict(counts),'advisory_topics':dict(topics),'routing_reasons':dict(reasons),'stored_to_advisory':dict(transitions),'context_priority':dict(priority),'seed_priority_top':dict(model_priority),'context_security':dict(security),'note':'Unlabelled, read-only advisory replay. No automatic category/priority/security changes, no accuracy or false-positive claims.'}

def report_summary(path):
    r=json.loads(Path(path).read_text(encoding='utf-8'));out={}
    for task,data in r['tasks'].items():
        winner=data['selected_by_policy_macro_f1'];out[task]={'selected':winner,'labels':data['labels'],'unsupported':data['unsupported'],'partitions':data['partitions'],'test':data['test'][winner]}
        if task=='topic':out[task]['enron_external']=data.get('enron_external')
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--topic-run',required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--gmail',action='store_true');a=p.parse_args();verify(a.embedding_dir,'embedding');b=load_local(a.topic_run,a.embedding_dir);embed=Embeddings(a.embedding_dir,a.device);labels,centers=bank(embed);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    result={'previous_frozen_evaluation':report_summary(Path(a.topic_run)/'report.json'),'challenge':challenge(embed,b,labels,centers),'production_ready':False}
    if a.gmail:
        from app import DATA,connect
        if not (DATA/'mail.vault').is_file():raise ValueError('Existing encrypted vault required')
        db=connect()
        try:result['gmail']=replay(db.execute('SELECT * FROM messages').fetchall(),b,embed,labels,centers)
        finally:db.close()
    atomic_json(out/'report.json',result);print(json.dumps(result,indent=2,ensure_ascii=True))
if __name__=='__main__':main()
