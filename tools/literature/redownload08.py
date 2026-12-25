import requests, os, pypdf, time
h={'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36','Accept':'application/pdf,application/octet-stream,*/*','Referer':'https://www.mdpi.com/'}
urls=['https://www.mdpi.com/2079-9292/12/8/1802/pdf?version=1681184732','https://mdpi-res.com/d_attachment/electronics/electronics-12-01802/article_deploy/electronics-12-01802-v2.pdf','https://mdpi-res.com/d_attachment/electronics/electronics-12-01802/article_deploy/electronics-12-01802.pdf']
name=os.path.join('literature','08_Khan_2023_Lightweight_CNN.pdf')
for url in urls:
    try:
        print('TRY',url,flush=True)
        r=requests.get(url,headers=h,timeout=(15,90),allow_redirects=True)
        print(r.status_code,r.headers.get('content-type'),len(r.content),r.url[:100],flush=True)
        if r.status_code==200 and r.content[:5]==b'%PDF-':
            open(name,'wb').write(r.content)
            rr=pypdf.PdfReader(name)
            print('OK pages',len(rr.pages),'bytes',len(r.content),flush=True)
            break
    except Exception as e: print('ERR',repr(e),flush=True)
