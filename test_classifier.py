import unittest, base64
from classifier import classify, clean_body, html_text
from providers import part_text
class Tests(unittest.TestCase):
    def test_clear_categories(self):
        for subject,body,expected in [('University exam schedule','See class schedule for the semester.','Academic'),('Order confirmation','Order number 123, estimated delivery tomorrow.','Shopping'),('Interview scheduled','Confirm attendance with the hiring manager.','Job and career'),('Security alert','New device detected. Do not share this code.','Security'),('Special offer','Shop now with a promo code.','Promotions'),('Bank statement','Billing period ended; amount due is 100.','Finance'),('Flight confirmation','Departure time changed; flight number 22.','Travel'),('Weekly digest','View in browser or unsubscribe.','Newsletter'),('Project update','Review milestone and action items.','Work'),('Birthday party','RSVP and celebrate with us.','Personal')]:
            with self.subTest(expected=expected): self.assertEqual(classify(subject,body).category,expected)
    def test_unknown(self): self.assertEqual(classify('Hello','How are you?').category,'Needs review')
    def test_repetition(self): self.assertEqual(classify('invoice','invoice '*100).category,'Needs review')
    def test_conflict(self): self.assertEqual(classify('Invoice and order confirmation','Amount due, order number.').category,'Needs review')
    def test_quote(self): self.assertEqual(classify('Re: Hi','Thanks!\nOn Monday Alice wrote:\nOrder confirmation\nOrder number 5').category,'Needs review')
    def test_risk(self): self.assertTrue(classify('Hello','Please send your password now.').risk_evidence)
    def test_not_safe_claim(self): self.assertEqual(classify('Hello','Normal mail').risk,'No obvious indicators detected')
    def test_html(self): self.assertEqual(html_text('<p>Hello</p><script>invoice</script><blockquote>old</blockquote>').strip(),'Hello')
    def test_attachment(self): self.assertEqual(part_text({'filename':'file.txt','mimeType':'text/plain','body':{'data':'aGVsbG8'}}),'')
    def test_mime(self):
        p=lambda t,s:{'mimeType':t,'body':{'data':base64.urlsafe_b64encode(s.encode()).decode()}}
        self.assertEqual(part_text({'mimeType':'multipart/alternative','parts':[p('text/html','<p>other</p>'),p('text/plain','hello')]}),'hello')
    def test_urgency(self): self.assertEqual(classify('Action required','Deadline today').priority,'Review for urgency')
    def test_sender_spoof(self): self.assertEqual(classify('Hi','Hello','Bank statement <random@example.com>').category,'Needs review')
if __name__=='__main__': unittest.main()
