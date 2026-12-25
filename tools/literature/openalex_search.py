import urllib.request, json, urllib.parse
q = urllib.parse.quote('traffic sign recognition deep learning')
url = f'https://api.openalex.org/works?search={q}&filter=is_oa:true&per-page=25&select=id,title,publication_year,doi,open_access,primary_location,authorships,cited_by_count'
req = urllib.request.Request(url, headers={'User-Agent':'research-assistant/1.0 (mailto:student@example.com)'})
r = json.load(urllib.request.urlopen(req, timeout=40))
for w in r['results']:
    loc = w.get('primary_location') or {}
    src = ((loc.get('source') or {}).get('display_name')) or ''
    auths = ', '.join(a['author']['display_name'] for a in w.get('authorships', [])[:3])
    print(f"{w['publication_year']} | cites={w['cited_by_count']} | {w['title']}\n  {auths}\n  {src}\n  {w['open_access'].get('oa_url')}\n  {w.get('doi')}")
