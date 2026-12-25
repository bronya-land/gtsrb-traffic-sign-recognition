import os, pypdf, re
for fn in sorted(os.listdir('literature')):
    if not fn.lower().endswith('.pdf'): continue
    p=os.path.join('literature',fn)
    try:
        r=pypdf.PdfReader(p)
        txt=(r.pages[0].extract_text() or '').replace('\n',' ')
        print(f"{fn} | {os.path.getsize(p)/1024/1024:.2f} MB | {len(r.pages)} pages")
        print('  ',re.sub(r'\s+',' ',txt)[:300])
    except Exception as e: print('ERR',fn,e)
