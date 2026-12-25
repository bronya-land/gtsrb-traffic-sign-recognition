import urllib.request, urllib.parse, json, time
titles=[
 'Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition',
 'Multi-column deep neural network for traffic sign classification',
 'Traffic sign recognition with multi-scale convolutional networks',
]
for t in titles:
    url='https://api.semanticscholar.org/graph/v1/paper/search?'+urllib.parse.urlencode({'query':t,'limit':3,'fields':'title,year,venue,authors,openAccessPdf,externalIds,citationCount'})
    req=urllib.request.Request(url,headers={'User-Agent':'research/1.0'})
    try:
        r=json.load(urllib.request.urlopen(req,timeout=40))
        print('\n###',t)
        for p in r.get('data',[]):
            print(p.get('year'), '|', p.get('title'), '|', p.get('venue'), '| cites', p.get('citationCount'))
            print('  ', p.get('openAccessPdf'), p.get('externalIds'))
    except Exception as e: print('ERR',t,e)
    time.sleep(2)
