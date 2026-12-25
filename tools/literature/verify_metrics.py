import pypdf, os, re
for fn in ['01_Sermanet_LeCun_2011_MultiScale_CNN.pdf','02_Ciresan_2012_MultiColumn_DNN.pdf','03_Wong_2018_MicronNet.pdf','06_Zhu_Yan_2022_TrafficSign_DL.pdf','07_Farzipour_2023_LocalViT.pdf','08_Khan_2023_Lightweight_CNN.pdf']:
    r=pypdf.PdfReader(os.path.join('literature',fn))
    print('\n====',fn)
    for i,p in enumerate(r.pages):
        t=p.extract_text() or ''
        hits=[]
        for line in t.splitlines():
            if re.search(r'98\.9|99\.1|99\.46|98\.41|92\.06|99\.66|99\.8|98\.97|97\.70|90\.14',line):
                hits.append(line)
        if hits:
            print('PAGE',i+1)
            print('\n'.join(hits[:8]))
