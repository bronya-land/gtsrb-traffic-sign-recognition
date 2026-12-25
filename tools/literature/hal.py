import requests, json
for u in ['https://api.archives-ouvertes.fr/search/?q=halId_s:hal-04701571&fl=title_s,fileMain_s,uri_s,doiId_s&wt=json',
          'https://api.archives-ouvertes.fr/search/?q=title_t:%22A%20Comprehensive%20Survey%20and%20Analysis%20of%20Traffic%20Sign%20Recognition%20Systems%22&fl=title_s,fileMain_s,uri_s,doiId_s,halId_s&wt=json']:
    r=requests.get(u,timeout=30); print(r.status_code); print(r.text[:2000])
