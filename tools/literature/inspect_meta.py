import json, os
p='literature_metadata.json'
print('EXISTS', os.path.exists(p))
if os.path.exists(p):
    d=json.load(open(p,encoding='utf-8'))
    print(type(d), len(d) if hasattr(d,'__len__') else '')
    if isinstance(d,dict):
        print(list(d)[:20])
        for k,v in d.items():
            if isinstance(v,dict):
                print('\nKEY',k)
                print({kk:v.get(kk) for kk in ('title','authors','year','venue','volume','issue','pages','doi','publication_year') if kk in v})
    elif isinstance(d,list):
        for v in d[:20]:
            if isinstance(v,dict):
                print('\n', {kk:v.get(kk) for kk in ('title','authors','year','venue','volume','issue','pages','doi') if kk in v})
