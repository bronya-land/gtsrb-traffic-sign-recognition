import urllib.request, json, urllib.parse, os, sys
queries = [
 'Man vs computer benchmarking machine learning algorithms traffic sign recognition',
 'Multi-column deep neural network for traffic sign classification',
 'Traffic sign recognition with multi-scale convolutional networks',
 'traffic sign recognition lightweight attention CNN GTSRB',
 'traffic sign recognition vision transformer',
]
for q in queries:
    url = f'https://api.openalex.org/works?search={urllib.parse.quote(q)}&filter=is_oa:true&per-page=8&select=title,publication_year,doi,open_access,cited_by_count,authorships'
    req = urllib.request.Request(url, headers={'User-Agent':'research-assistant/1.0'})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=40))
    except Exception as e:
        print('ERR', q, e); continue
    print('\n###', q)
    for w in r['results'][:8]:
        auth = ', '.join(a['author']['display_name'] for a in w.get('authorships', [])[:3])
        print(f"{w['publication_year']} cites={w['cited_by_count']} | {w['title']} | {auth}\n   {w['open_access'].get('oa_url')} | {w.get('doi')}")
