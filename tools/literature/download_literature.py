import os, requests, pypdf, time
os.makedirs('literature', exist_ok=True)
papers = [
 ('01_Sermanet_LeCun_2011_MultiScale_CNN.pdf', 'http://yann.lecun.com/exdb/publis/pdf/sermanet-ijcnn-11.pdf'),
 ('02_Ciresan_2012_MultiColumn_DNN.pdf', 'https://people.idsia.ch/~ciresan/data/nn2012_v3.pdf'),
 ('03_Wong_2018_MicronNet.pdf', 'https://arxiv.org/pdf/1804.00497'),
 ('04_Tabernik_2019_LargeScale_TrafficSign.pdf', 'https://arxiv.org/pdf/1904.00649'),
 ('05_Zhou_2021_RegionAttention.pdf', 'https://www.mdpi.com/1424-8220/21/3/686/pdf?version=1611579055'),
 ('06_Zhu_Yan_2022_TrafficSign_DL.pdf', 'https://link.springer.com/content/pdf/10.1007/s11042-022-12163-0.pdf'),
 ('07_Zheng_Jiang_2022_ViT_Evaluation.pdf', 'https://downloads.hindawi.com/journals/wcmc/2022/3041117.pdf'),
 ('08_Khan_2023_Lightweight_CNN.pdf', 'https://www.mdpi.com/2079-9292/12/8/1802/pdf?version=1681184732'),
 ('09_Wei_2024_MultiScale_Attention.pdf', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10900943/pdf/main.pdf'),
 ('10_Song_2025_EMobileViT.pdf', 'https://link.springer.com/content/pdf/10.1007/s44244-025-00024-2.pdf'),
]
headers = {'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36','Accept':'application/pdf,*/*'}
for name, url in papers:
    path=os.path.join('literature',name)
    if os.path.exists(path) and os.path.getsize(path)>50000:
        print('SKIP existing', name); continue
    try:
        with requests.get(url, headers=headers, timeout=90, stream=True, allow_redirects=True) as r:
            print(name, 'HTTP', r.status_code, 'ct', r.headers.get('content-type'), 'len', r.headers.get('content-length'))
            r.raise_for_status()
            with open(path,'wb') as f:
                for chunk in r.iter_content(65536):
                    if chunk: f.write(chunk)
        with open(path,'rb') as f: head=f.read(5)
        size=os.path.getsize(path)
        pages=''
        if head==b'%PDF-':
            try: pages=len(pypdf.PdfReader(path).pages)
            except Exception as e: pages='ERR '+str(e)
        print('  ->', name, size, 'bytes', head, 'pages=', pages)
    except Exception as e:
        print('FAILED', name, repr(e))
    time.sleep(1)
