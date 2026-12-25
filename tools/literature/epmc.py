import requests, json
u='https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:38420439%20AND%20SRC:MED&resultType=core&format=json'
r=requests.get(u,headers={'User-Agent':'Mozilla/5.0'},timeout=30); print(r.status_code)
d=r.json(); res=d['resultList']['result'][0]
print(res.get('fullTextUrlList'))
print('pmcid',res.get('pmcid'),'isOpenAccess',res.get('isOpenAccess'))
