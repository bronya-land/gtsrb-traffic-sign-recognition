import requests, json, time, re, urllib.parse
titles=[
'Traffic Sign Recognition with Multi-Scale Convolutional Networks',
'Multi-Column Deep Neural Network for Traffic Sign Classification',
'MicronNet: A Highly Compact Deep Convolutional Neural Network Architecture for Real-Time Embedded Traffic Sign Classification',
'Deep Learning for Large-Scale Traffic-Sign Detection and Recognition',
'Learning Region-Based Attention Network for Traffic Sign Recognition',
'Traffic sign recognition based on deep learning',
'Traffic Sign Recognition Using Local Vision Transformer',
'A Lightweight Convolutional Neural Network (CNN) Architecture for Traffic Sign Recognition in Urban Road Networks',
'MR-CNN: A Multi-Scale Region-Based Convolutional Neural Network for Small Traffic Sign Recognition',
'E-MobileViT: a lightweight model for traffic sign recognition',
'A Comprehensive Survey and Analysis of Traffic Sign Recognition Systems With Hardware Implementation',
]
for t in titles:
    u='https://api.crossref.org/works?'+urllib.parse.urlencode({'query.bibliographic':t,'rows':1,'select':'DOI,title,author,container-title,issued,volume,issue,page,URL'})
    try:
        r=requests.get(u,headers={'User-Agent':'lit-search/1.0 (mailto:student@example.com)'},timeout=30).json()
        it=r['message']['items'][0]
        au=', '.join((a.get('given','')+' '+a.get('family','')).strip() for a in it.get('author',[])[:4])
        print('\nTITLE:',it.get('title',[''])[0])
        print('DOI:',it.get('DOI'),'|',it.get('container-title',[''])[0] if it.get('container-title') else '','|',it.get('issued',{}).get('date-parts'))
        print('AUTH:',au,'| vol',it.get('volume'),'issue',it.get('issue'),'pages',it.get('page'))
    except Exception as e: print('ERR',t,e)
    time.sleep(0.5)
