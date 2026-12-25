from pathlib import Path
import re
try:
    import pypdf
except ImportError:
    pypdf = None
root=Path(__file__).resolve().parents[2]
pdfs=sorted((root/'literature').glob('*.pdf'))
print('PDF count:',len(pdfs))
for p in pdfs:
    if pypdf is not None:
        r=pypdf.PdfReader(str(p))
        print(f'{p.name}: {len(r.pages)} pages, {p.stat().st_size/1024/1024:.2f} MB')
    else:
        print(f'{p.name}: {p.stat().st_size/1024/1024:.2f} MB (pypdf not installed, skip page count)')
text=(root/'docs'/'literature'/'references.bib').read_text(encoding='utf-8')
print('Bib entries:',len(re.findall(r'^@',text,flags=re.M)))
print('Braces balanced:',text.count('{')==text.count('}'))
index=(root/'docs'/'literature'/'文献综述与阅读索引.md').read_text(encoding='utf-8')
for p in pdfs:
    assert p.name in index, p.name
print('All PDF filenames referenced in index.')
print('Index chars:',len(index))
