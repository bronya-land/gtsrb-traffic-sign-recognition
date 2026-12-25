import pypdf, os, re
files=['02_Ciresan_2012_MultiColumn_DNN.pdf','05_Zhou_2021_RegionAttention.pdf','07_Farzipour_2023_LocalViT.pdf','09_Liu_2019_MR_CNN.pdf','10_Song_2025_EMobileViT.pdf','11_Triki_2024_Survey_Hardware.pdf','04_Tabernik_2019_LargeScale_TrafficSign.pdf']
for fn in files:
    r=pypdf.PdfReader(os.path.join('literature',fn))
    text='\n'.join((p.extract_text() or '') for p in r.pages[:3])
    print('\n\n===== ',fn,' =====')
    for line in text.splitlines():
        s=line.strip()
        if re.search(r'(accuracy|param|dataset|GTSRB|Belgian|99\.|9[0-9]\.\d+%|mAP|precision|recall|FLOP|model size|hours|ms\b|FPS|speed)',s,re.I):
            print(s[:260])
