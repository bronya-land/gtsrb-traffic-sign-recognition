import pypdf, os, re
checks={
 '10_Song_2025_EMobileViT.pdf': r'(parameters|FLOPs|Table 4|Table 5)',
 '08_Khan_2023_Lightweight_CNN.pdf': r'(trainable parameters|Table 4|Table 5)',
 '03_Wong_2018_MicronNet.pdf': r'(parameters|MB|microseconds|accuracy)',
 '05_Zhou_2021_RegionAttention.pdf': r'(97\.|96\.|parameters|FLOP|attention)',
 '07_Farzipour_2023_LocalViT.pdf': r'(parameters|speed|FPS|99\.66|99\.8)',
}
out=[]
for fn,pat in checks.items():
    r=pypdf.PdfReader(os.path.join('literature',fn))
    text='\n'.join((p.extract_text() or '') for p in r.pages)
    out.append('\n===== '+fn)
    count=0
    for m in re.finditer(pat,text,re.I):
        s=max(0,m.start()-130); e=min(len(text),m.end()+220)
        out.append('... '+re.sub(r'\s+',' ',text[s:e]))
        count+=1
        if count>=12: break
open('notes_extract.txt','w',encoding='utf-8').write('\n'.join(out))
print('written',len(out))
