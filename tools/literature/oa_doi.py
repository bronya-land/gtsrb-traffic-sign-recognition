import urllib.request, json
dois=['10.1016/j.neunet.2012.02.016','10.1016/j.neunet.2012.02.024','10.1109/ijcnn.2011.6033589']
for d in dois:
    url='https://api.openalex.org/works/https://doi.org/'+d
    try:
        w=json.load(urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'research/1.0'}),timeout=30))
        print('\n',w['title'],w['publication_year'])
        print('OA:',w['open_access'])
        for l in w.get('locations',[]):
            print(' ',l.get('is_oa'), l.get('landing_page_url'), '| PDF:', l.get('pdf_url'))
    except Exception as e: print('ERR',d,e)
