import os, requests, pypdf, time
papers = [
 ('07_Zheng_Jiang_2022_ViT_Evaluation.pdf', ['https://onlinelibrary.wiley.com/doi/pdfdirect/10.1155/2022/3041117','https://downloads.hindawi.com/journals/wcmc/2022/3041117.pdf']),
 ('09_Wei_2024_MultiScale_Attention.pdf', ['https://pmc.ncbi.nlm.nih.gov/articles/PMC10900943/pdf/main.pdf','https://europepmc.org/articles/PMC10900943?pdf=render']),
 ('10_Song_2025_EMobileViT.pdf', ['https://link.springer.com/content/pdf/10.1007/s44244-025-00024-2.pdf']),
]
headers={'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36','Accept':'application/pdf,*/*'}
for name, urls in papers:
    path=os.path.join('literature',name)
    if os.path.exists(path) and os.path.getsize(path)>50000:
        print('SKIP existing',name,flush=True); continue
    done=False
    for url in urls:
        try:
            print('TRY',name,url,flush=True)
            with requests.get(url,headers=headers,timeout=(15,45),stream=True,allow_redirects=True) as r:
                print('HTTP',r.status_code,'ct',r.headers.get('content-type'),'len',r.headers.get('content-length'),flush=True)
                r.raise_for_status()
                with open(path,'wb') as f:
                    for chunk in r.iter_content(65536):
                        if chunk: f.write(chunk)
            with open(path,'rb') as f: head=f.read(5)
            size=os.path.getsize(path); pages=''
            if head==b'%PDF-':
                try: pages=len(pypdf.PdfReader(path).pages)
                except Exception as e: pages='ERR '+str(e)
            print('  ->',size,'bytes',head,'pages=',pages,flush=True)
            if head==b'%PDF-' and pages: done=True; break
            else: os.remove(path)
        except Exception as e:
            print('FAILED',repr(e),flush=True)
            if os.path.exists(path): os.remove(path)
        time.sleep(1)
    print('RESULT',name,done,flush=True)
