import requests
headers={'User-Agent':'Mozilla/5.0'}
for u in ['https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id=PMC10900943','https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/PMC10900943/unicode']:
    try:
        r=requests.get(u,headers=headers,timeout=30)
        print(u,r.status_code,r.headers.get('content-type'),len(r.content))
        print(r.text[:1500])
    except Exception as e: print('ERR',e)
