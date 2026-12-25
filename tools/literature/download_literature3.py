import requests, os, pypdf
headers={'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36','Accept':'application/pdf,*/*'}
items=[
 ('07_Farzipour_2023_LocalViT.pdf','https://arxiv.org/pdf/2311.06651'),
 ('09_Wei_2024_MultiScale_Attention.pdf','https://www.cell.com/action/showPdf?pii=S2405-8440(24)02213-8'),
 ('09_Wei_2024_MultiScale_Attention.pdf','https://www.cell.com/heliyon/pdf/S2405-8440(24)02213-8.pdf'),
]
for name,url in items:
    path=os.path.join('literature',name)
    if os.path.exists(path) and os.path.getsize(path)>50000:
        print('SKIP',name,flush=True); continue
    try:
        print('TRY',url,flush=True)
        with requests.get(url,headers=headers,timeout=(15,45),stream=True,allow_redirects=True) as r:
            print('HTTP',r.status_code,r.headers.get('content-type'),r.headers.get('content-length'),flush=True)
            r.raise_for_status()
            tmp=path+'.part'
            with open(tmp,'wb') as f:
                for ch in r.iter_content(65536):
                    if ch: f.write(ch)
        with open(tmp,'rb') as f: head=f.read(5)
        pages=''
        if head==b'%PDF-':
            try: pages=len(pypdf.PdfReader(tmp).pages)
            except Exception as e: pages='ERR '+str(e)
        print(' got',os.path.getsize(tmp),head,'pages',pages,flush=True)
        if head==b'%PDF-' and pages:
            os.replace(tmp,path)
        else:
            os.remove(tmp)
    except Exception as e:
        print('FAILED',repr(e),flush=True)
        for p in [path+'.part']:
            if os.path.exists(p): os.remove(p)
