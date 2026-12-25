import urllib.request, json
dois=['10.1109/access.2018.2873948','10.1109/access.2024.3459708','10.1016/j.heliyon.2024.e26182','10.1155/2022/3041117','10.3390/s21030686','10.3390/electronics12081802','10.1007/s44244-025-00024-2','10.1007/s11042-022-12163-0']
for d in dois:
    url='https://api.openalex.org/works/https://doi.org/'+d
    try:
        w=json.load(urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'research/1.0'}),timeout=30))
        print('\n',w['title'],w['publication_year'],'OA',w['open_access'].get('oa_url'))
        for l in w.get('locations',[]):
            if l.get('pdf_url') or l.get('is_oa'):
                print(' ',l.get('is_oa'), l.get('pdf_url'), '|', l.get('landing_page_url'))
    except Exception as e: print('ERR',d,e)
