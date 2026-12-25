import pypdf, os, re
r=pypdf.PdfReader(os.path.join('literature','10_Song_2025_EMobileViT.pdf'))
for i,p in enumerate(r.pages):
    t=(p.extract_text() or '')
    if '92.55' in t or 'Ablation' in t or 'ablation' in t:
        print('PAGE',i+1)
        for line in t.splitlines():
            if '92.55' in line or 'Ablation' in line or 'ablation' in line or 'ELA' in line:
                print(line)
