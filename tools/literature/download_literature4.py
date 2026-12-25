import requests, os, pypdf
h={'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36','Accept':'application/pdf,*/*','Referer':'https://ieeexplore.ieee.org/'}
items=[
 ('11_Triki_2024_Survey_Hardware.pdf','https://ieeexplore.ieee.org/ielx8/6287639/10380310/10679144.pdf?tp=&arnumber=10679144&isnumber=10380310'),
 ('09_Liu_2019_MR_CNN.pdf','https://ieeexplore.ieee.org/ielx7/6287639/8600701/08701699.pdf'),
]
for name,url in items:
    path=os.path.join('literature',name)
    if os.path.exists(path) and os.path.getsize(path)>50000:
        print('SKIP',name); continue
    try:
        print('TRY',url,flush=True)
        with requests.get(url,headers=h,timeout=(15,45),stream=True,allow_redirects=True) as r:
            print('HTTP',r.status_code,r.headers.get('content-type'),r.headers.get('content-length'),r.url[:120],flush=True)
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
        if head==b'%PDF-' and pages: os.replace(tmp,path)
        else: os.remove(tmp)
    except Exception as e:
        print('FAILED',repr(e),flush=True)
        if os.path.exists(path+'.part'): os.remove(path+'.part')
