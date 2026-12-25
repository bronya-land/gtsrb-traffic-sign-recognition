import pypdf, os, re
for fn in ['10_Song_2025_EMobileViT.pdf','08_Khan_2023_Lightweight_CNN.pdf']:
    r=pypdf.PdfReader(os.path.join('literature',fn))
    print('\n=====',fn,len(r.pages))
    for i,p in enumerate(r.pages):
        t=p.extract_text() or ''
        if re.search(r'Table\s*5|Comparison table|Comparative analysis',t):
            print('PAGE',i+1)
            print(t[:3500])
