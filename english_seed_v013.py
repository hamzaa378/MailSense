"""Authored synthetic topic examples. Family variants are not independent observations."""
from hashlib import sha256
from data_v011a import TOPICS
# Each line is a distinct scenario, not a paraphrase of a real inbox message.
BANK={
'Academic': '''Course registration|Select your elective courses in the student portal before registration closes.
Exam timetable|The revised examination schedule is available for students in the mathematics department.
Assignment submission|Please submit your lab report through the course platform by Friday.
Scholarship decision|Your university scholarship application has been approved for the next semester.
Office hours|The lecturer will hold an extra tutorial for students studying calculus.
Library account|The campus library has renewed the books borrowed for your dissertation.
Research seminar|The graduate school announces a doctoral research methods seminar.
Grade release|Your assessment marks are now visible in the university learning system.''',
'Work': '''Project handover|Please send the implementation notes to the engineering team before Monday.
Sprint status|The development team completed the integration milestone and will review remaining defects.
Meeting minutes|The project team agreed on the deliverables for the next release.
Procurement review|Our department needs the approved supplier list for the internal procurement process.
Team availability|The operations team has updated the staff coverage schedule.
Policy revision|The company has revised its internal remote working procedure.
Client deliverable|Please review the draft presentation before the customer meeting.
Quarterly plan|The product group has prepared a roadmap for internal review.''',
'Personal': '''Weekend plans|Would you like to come over for dinner with us this weekend?
Family update|We arrived at the house and everyone is doing well.
Borrowed book|I found the novel you lent me and will bring it back next time.
Catch up|It has been a while since we spoke. How have you been?
Home visit|My sister is staying with us for a few days.
Shared photos|I took some lovely pictures during our family walk.
Dinner arrangements|Could you bring a dessert when you visit us?
Checking in|I hope your new apartment is comfortable and you are settling in.''',
'Finance': '''Monthly statement|Your bank statement for the previous billing cycle is available for review.
Invoice balance|Payment is due on 15 March 2027 for the outstanding invoice.
Transfer confirmation|Your scheduled bank transfer was processed successfully.
Tax document|Your annual tax certificate is ready to download from your account.
Card transaction|A purchase has been recorded on your credit card account.
Refund processed|The refunded amount will appear in your bank balance shortly.
Insurance premium|The policy renewal premium is due next month.
Interest summary|The savings account interest for the quarter has been credited.''',
'Shopping': '''Order received|Your purchase has been confirmed and the warehouse is preparing your parcel.
Shipment dispatched|The courier has collected your order and tracking is available.
Return approved|Your returned item has been accepted by the retailer.
Pickup ready|Your online order is ready for collection at the store counter.
Delivery completed|The package was delivered to the designated reception desk.
Replacement item|A replacement for the damaged product is being shipped.
Backorder notice|The item you purchased is temporarily out of stock and will ship later.
Receipt for purchase|Your order receipt lists the items bought and their quantities.''',
'Promotions': '''Seasonal sale|Browse the summer collection with discounted prices this week.
Member offer|Members can enjoy savings on selected home accessories.
Product launch|Discover the new range of headphones available in our store.
Bundle discount|Purchase two items together and receive a promotional discount.
Clearance event|Explore the clearance selection while stocks last.
Free shipping offer|Shipping fees are waived on eligible purchases this weekend.
Early access|Subscribers can browse our upcoming sale before the public launch.
Coupon announcement|Our new discount voucher is available for your next purchase.''',
'Travel': '''Flight itinerary|Your flight reservation is confirmed with departure and arrival details.
Hotel booking|Your room reservation has been accepted for the dates requested.
Train ticket|The railway operator has issued your reserved seat ticket.
Gate update|The departure gate for your booked flight has changed.
Car hire|The rental vehicle will be available at the airport pickup desk.
Travel insurance|Your trip coverage certificate is attached to your reservation record.
Boarding reminder|Online check-in is open for your upcoming journey.
Booking amendment|Your requested change to the travel itinerary has been processed.''',
'Job and career': '''Interview invitation|The recruitment team would like to schedule an interview for the analyst role.
Application received|Thank you for applying for the open software engineer position.
Offer letter|The hiring manager has prepared your employment offer for review.
Recruiter followup|Could you share your availability for a discussion about the vacancy?
Application update|Your candidacy has progressed to the technical assessment stage.
Career fair|Meet employers who are recruiting graduates at the upcoming career fair.
Reference request|The hiring team is requesting professional references for your application.
Internship result|Your internship application has been shortlisted by the selection panel.''',
'Security': '''New sign-in|A sign-in from a new device was recorded. Review your account activity in the official app.
Password changed|The password on your account was recently changed. No reply is required.
Verification code|Your account confirmation code is available in the official application. Never share it.
Recovery settings|The recovery phone settings for your account were updated.
Session ended|An active session on your account has been signed out for security reasons.
Two-factor setup|Two-factor authentication was enabled successfully on your account.
Security review|Your account security checkup is available in the official settings page.
Device removed|A trusted device was removed from your account.''',
'Newsletter': '''Weekly digest|Here is our weekly roundup of published stories and announcements.
Science bulletin|This edition summarizes recent scientific discoveries for subscribers.
Industry briefing|Our monthly newsletter covers market developments and analysis.
Community newsletter|Read the latest community news in this subscription edition.
Literary review|This month's reading digest includes book reviews and essays.
Technology digest|The latest edition brings together technology news from the past week.
Health bulletin|This subscriber bulletin summarizes general wellness articles.
Editorial roundup|Our periodic publication collects the editor's recommended stories.''',
'Account onboarding': '''Welcome to the service|Your new account has been created. Explore the getting started guide.
Complete your profile|Add your preferences to personalize your newly registered account.
Workspace setup|Your workspace is ready and the setup tutorial is available.
First steps|Learn how to navigate the service after joining our platform.
Account activated|Your registration is complete and you can start using the service.
Welcome tour|The introductory product tour explains the main features for new users.
New membership|Your membership has started and the member guide is ready.
Setup checklist|Finish the introductory checklist to configure your new dashboard.''',
'Greetings': '''Birthday wishes|Wishing you a wonderful birthday and a happy year ahead.
Holiday greeting|May you and your family enjoy a peaceful holiday season.
Congratulations|Warm congratulations on your achievement and best wishes for the future.
New year wishes|Happy New Year. Wishing you good health and happiness.
Festival greetings|Sending warm wishes to you and your loved ones on this festival.
Anniversary wishes|Congratulations on your anniversary and many happy years together.
Thank you note|Thank you for your kindness. Sending our warmest regards.
Good luck|Best wishes for your upcoming milestone. We are cheering for you.''',
'Content and discussions': '''Discussion reply|A participant replied to the question you posted in the community forum.
Recommended article|Here is an article related to the topics you follow.
New comment|A reader commented on your published post in the discussion thread.
Community question|Members are discussing a new question in your subscribed forum.
Thread update|There are new contributions to the discussion you joined.
Published essay|A new essay is available from the author you follow.
Answer notification|Your question received a response from another community member.
Reading suggestion|We selected a discussion about the subject you were exploring.''',
'Other': '''Generic acknowledgement|This message acknowledges receipt of an unspecified communication without additional details.
Blank administrative notice|This is a general notice with no specific topic or requested action.
Misaddressed message|This communication appears to have reached the wrong destination.
Formatting check|This is a test message to verify text formatting only.
Placeholder notice|This message is a placeholder and contains no substantive information.
Receipt acknowledgement|We acknowledge your message without further information about its subject.
Unspecified announcement|A general update is provided without identifying the activity or event.
Mail test|This message was sent only to check that email transmission works.''',
'Events and invitations': '''Conference invitation|You are invited to attend the annual conference on Saturday.
Workshop registration|Your place at the upcoming workshop has been reserved.
Calendar invitation|Please confirm attendance at the scheduled gathering by Thursday.
Venue change|The public event will take place at a different hall.
Webinar reminder|The online talk begins at the time listed in your invitation.
Community gathering|Join the community event at the local meeting hall.
Exhibition opening|The organizers invite guests to the exhibition opening reception.
Event cancellation|The planned gathering has been cancelled and no attendance is expected.''',
'Customer support': '''Support ticket|The help desk has opened a ticket for the issue you reported.
Troubleshooting response|Our support team has provided steps to resolve the reported problem.
Case escalation|Your service request has been escalated to a specialist.
Issue resolved|The support agent confirmed that the reported fault has been corrected.
Service feedback|Please tell us whether the assistance you received resolved your issue.
Technical assistance|A technician will contact you about your reported service problem.
Ticket followup|The support team requests more information to investigate your case.
Case closed|Your customer service request has been closed after resolution.''',
}
PARTS=('train','calibration','policy','test')
FAMILY_PARTS=('train','train','train','train','calibration','policy','test','test')
# Distinct additional multilabel scenarios; not combinations of held-out text.
MULTI=[('train',('Shopping','Finance'),'Order payment receipt','Your online purchase receipt confirms the card payment and the items ordered.'),('train',('Academic','Events and invitations'),'Campus lecture invitation','Students are invited to a university guest lecture next week.'),('calibration',('Travel','Finance'),'Ticket refund','The airline confirmed cancellation of your booked flight and reimbursement to your bank account.'),('policy',('Work','Events and invitations'),'Staff workshop invitation','The department invites employees to an internal planning workshop.'),('test',('Security','Account onboarding'),'New account protection','Your newly registered account is ready. Set up two-factor authentication in official settings.'),('test',('Job and career','Travel'),'Interview travel arrangements','The recruiter has confirmed your interview and booked your train ticket.')]

def seeds():
    assert set(BANK)==set(TOPICS)
    rows=[]
    def add(labels,subject,body,group,part,priority=None):
        for i,(prefix,suffix) in enumerate([('',''),('Hello,\n','\nRegards.'),('Good day,\n','\nThank you.'),('Dear recipient,\n','\nBest regards.')]):
            b=prefix+body+suffix;t=subject+'\n'+b
            rows.append(dict(id=sha256(t.encode()).hexdigest(),subject=subject,body=b,text=t,topics=list(labels),group=group,part=part,source='authored_v013',origin='synthetic_authored',language='en',importance=priority))
    for label,lines in BANK.items():
        for j,line in enumerate(lines.splitlines()):
            s,b=line.split('|',1)
            # Explicit scenario-level priority: synthetic diagnostic labels, not inferred ground truth for real mail.
            priority='Low / informational' if label in ('Promotions','Newsletter','Greetings','Content and discussions','Other') else 'Normal'
            if label=='Security' and j in (0,1,3,5,6,7):priority='Important'
            if (label,j) in {('Academic',2),('Finance',1),('Work',0),('Events and invitations',2)}:priority='High'
            if (label,j) in {('Job and career',0),('Customer support',6),('Personal',6),('Account onboarding',7)}:priority='Important'
            add((label,),s,b,f'authored:{label}:{j}',FAMILY_PARTS[j],priority)
    for i,(part,labels,s,b) in enumerate(MULTI):add(labels,s,b,f'authored:multi:{i}',part,'Normal')
    return rows

# Extra priority-only families supply the underrepresented High and Important classes.
# These have no topic annotation and are not negative topic examples.
PRIORITY_BANK={
 'High': [('Service outage','You must confirm the emergency incident response before 18:00 today.'),('Closing deadline','Please upload the signed form by 12 January 2027.'),('Urgent attendance','Please confirm attendance before tomorrow; the appointment cannot be moved.'),('Final submission','The report is due on 20 February 2027. Please submit it before that date.'),('Access expiration','Please complete the required access renewal by today.'),('Payment deadline','Payment is due on 18 April 2027. Please pay before the deadline.'),('Registration closes','Please register by 22 May 2027 to retain the reserved place.'),('Time-sensitive review','Please approve the final document by tomorrow morning.')],
 'Important': [('Document review','Could you review the attached draft when you have a chance?'),('Contact update','Please update your contact preferences in the official portal.'),('Reference details','Please provide the requested professional reference.'),('Return of equipment','Please return the borrowed equipment to the reception desk.'),('Signature request','Please sign the form and return it to the office.'),('Availability request','Could you share your availability for a consultation?'),('Account review','Please review the recent activity in your official account settings.'),('Requested feedback','Please send your feedback on the proposed plan.')],
}

def priority_seeds():
    rows=[]
    for label,bank in PRIORITY_BANK.items():
        for j,(s,b) in enumerate(bank):
            for i,(pre,post) in enumerate([('',''),('Hello,\n','\nThank you.'),('Good day,\n','\nRegards.'),('Dear recipient,\n','\nBest wishes.')]):
                body=pre+b+post;t=s+'\n'+body
                rows.append(dict(id=sha256(t.encode()).hexdigest(),subject=s,body=body,text=t,topics=None,group=f'priority:{label}:{j}',part=FAMILY_PARTS[j],source='authored_v013',origin='synthetic_authored',language='en',importance=label))
    return rows
