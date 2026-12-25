import pypdf, os, re
for fn, pats in [('05_Zhou_2021_RegionAttention.pdf',['93.57','5806','43,290']),('10_Song_2025_EMobileViT.pdf',['99.61','99.26','97.34','4.77']),('11_Triki_2024_Survey_Hardware.pdf',['Jetson','Raspberry','real-time'])]:
    r=pypdf.PdfReader(os.path.join('literature',fn))
    print('\n====',fn)
    for i,p in enumerate(r.pages):
        t=p.extract_text() or ''
        hits=[line for line in t.splitlines() if any(x in line for x in pats)]
        if hits:
            print('PAGE',i+1)
            print('\n'.join(hits[:10]))
