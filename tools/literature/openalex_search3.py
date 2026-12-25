import urllib.request, json, urllib.parse
queries = [
 'survey traffic sign detection recognition deep learning',
 'traffic sign recognition benchmark GTSRB Stallkamp',
]
for q in queries:
    url=f'https://api.openalex.org/works?search={urllib.parse.quote(q)}&filter=is_oa:true&per-page=10&select=title,publication_year,doi,open_access,cited_by_count,authorships,primary_location'
    r=json.load(urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'research/1.0'}),timeout=40))
    print('\n###',q)
    for w in r['results']:
        auth=', '.join(a['author']['display_name'] for a in w.get('authorships',[])[:3])
        print(f"{w['publication_year']} cites={w['cited_by_count']} | {w['title']} | {auth}\n   {w['open_access'].get('oa_url')} | {w.get('doi')}")
