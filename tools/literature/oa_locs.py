import urllib.request, json
for d in ['10.1155/2022/3041117','10.1016/j.heliyon.2024.e26182','10.1109/access.2024.3459708']:
    w=json.load(urllib.request.urlopen(urllib.request.Request('https://api.openalex.org/works/https://doi.org/'+d,headers={'User-Agent':'research/1.0'}),timeout=30))
    print('\n',w['title'])
    for l in w.get('locations',[]):
        print(' ',l.get('is_oa'),'|',l.get('pdf_url'),'|',l.get('landing_page_url'),'|',(l.get('source') or {}).get('display_name'))
