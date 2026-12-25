import pypdf, os, re, sys
files=['03_Wong_2018_MicronNet.pdf','06_Zhu_Yan_2022_TrafficSign_DL.pdf','08_Khan_2023_Lightweight_CNN.pdf']
for fn in files:
    r=pypdf.PdfReader(os.path.join('literature',fn))
    text='\n'.join((p.extract_text() or '') for p in r.pages[:2])
    print('\n\n===== ',fn,' =====')
    for line in text.splitlines():
        s=line.strip()
        if re.search(r'(accuracy|param|dataset|GTSRB|Belgian|99\.|mAP|precision|recall|FLOP|model size|Table)',s,re.I):
            print(s[:240])
