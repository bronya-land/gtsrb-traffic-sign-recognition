import requests, json, time
dois=[
'10.1109/ijcnn.2011.6033589',
'10.1016/j.neunet.2012.02.023',
'10.1109/access.2018.2873948',
'10.1109/tits.2019.2913588',
'10.3390/s21030686',
'10.1007/s11042-022-12163-0',
'10.1109/iccke60553.2023.10326288',
'10.3390/electronics12081802',
'10.1109/access.2019.2913882',
'10.1007/s44244-025-00024-2',
'10.1109/access.2024.3459708',
]
def abstract(inv):
    if not inv: return ''
    pos=[]
    for w,ids in inv.items():
        for i in ids: pos.append((i,w))
    return ' '.join(w for _,w in sorted(pos))
out=[]
for d in dois:
    try:
        w=requests.get('https://api.openalex.org/works/https://doi.org/'+d,headers={'User-Agent':'lit-search/1.0'},timeout=30).json()
        meta={
          'doi':d,'title':w.get('title'),'year':w.get('publication_year'),
          'venue':((w.get('primary_location') or {}).get('source') or {}).get('display_name'),
          'authors':[a['author']['display_name'] for a in w.get('authorships',[])],
          'volume':w.get('biblio',{}).get('volume'),'issue':w.get('biblio',{}).get('issue'),
          'first_page':w.get('biblio',{}).get('first_page'),'last_page':w.get('biblio',{}).get('last_page'),
          'cited_by':w.get('cited_by_count'),'abstract':abstract(w.get('abstract_inverted_index'))
        }
        out.append(meta)
        print('\n###',meta['year'],meta['title'])
        print('Authors:',', '.join(meta['authors']))
        print('Venue:',meta['venue'],'| vol',meta['volume'],'issue',meta['issue'],'pages',meta['first_page'],'-',meta['last_page'],'| cites',meta['cited_by'])
        print('Abstract:',meta['abstract'][:800])
    except Exception as e: print('ERR',d,e)
    time.sleep(0.5)
json.dump(out,open('literature_metadata.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
