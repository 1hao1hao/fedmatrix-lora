"""Measure review layout and render page proofs in a temporary directory."""
from pathlib import Path
from statistics import median
import re
import tempfile
import fitz
from PIL import Image

doc = fitz.open(Path(__file__).resolve().parents[1]/"main.pdf")
def body(p):
    return [s for b in p.get_text('dict')['blocks'] for l in b.get('lines',[]) for s in l['spans']
            if 65<s['origin'][0]<523 and 65<s['origin'][1]<789 and s['text'].strip()]
bottom, steps = [], []
for p in list(doc)[1:7]:
    for side in (0,1):
        y=sorted({round(s['origin'][1],2) for s in body(p) if (s['origin'][0]>298)==side
                  and 'NimbusRomNo9L-Regu' in s['font'] and 10.7<s['size']<11.1 and len(s['text'])>8})
        if y and max(y)>765:
            bottom.append(y[-1])
            steps.extend(b-a for a,b in zip(y,y[1:]) if 12<b-a<15)
print('full columns',bottom)
end=next(s for s in body(doc[7]) if s['text'].strip().endswith('and rounds.'))
x,y=end['origin']
gap=(median(bottom)-y)/median(steps)
print('end',x,y,'bottom',median(bottom),'leading',median(steps),'gap',gap)
print('limitations',doc[8].search_for('Limitations'))
assert x>300 and -0.1<=gap<=2 and doc[8].search_for('Limitations')
assert not doc.metadata['author']
folder=Path(tempfile.mkdtemp(prefix='acl-review-'))
print(folder)
sheet=Image.new('RGB',(3*314,3*444),'white')
for i,p in enumerate(list(doc)[:9]):
    file=folder/f'{i+1}.png'
    p.get_pixmap(dpi=150).save(file)
    page=Image.open(file)
    page.thumbnail((314,444))
    sheet.paste(page,(i%3*314,i//3*444))
    print(i+1, re.findall(r'(?:Figure|Table) \d+:', p.get_text()))
sheet.save(folder/'pages.png')
