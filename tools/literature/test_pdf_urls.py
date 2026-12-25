import requests
h={'User-Agent':'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36','Accept':'application/pdf','Referer':'https://pmc.ncbi.nlm.nih.gov/articles/PMC10900943/'}
for u in ['https://pmc.ncbi.nlm.nih.gov/articles/PMC10900943/pdf/main.pdf','https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10900943/pdf/main.pdf','https://europepmc.org/articles/PMC10900943?pdf=render','https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10900943/fullTextXML']:
    try:
        r=requests.get(u,headers=h,timeout=40,allow_redirects=True)
        print('\n',u,r.status_code,r.headers.get('content-type'),r.headers.get('content-length'),r.url)
        print(r.content[:120])
    except Exception as e: print('ERR',u,e)
