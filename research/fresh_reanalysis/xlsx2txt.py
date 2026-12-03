import zipfile,re,sys,html
z=zipfile.ZipFile(sys.argv[1])
ss=[]
if 'xl/sharedStrings.xml' in z.namelist():
    x=z.read('xl/sharedStrings.xml').decode('utf8')
    for si in re.findall(r'<si>(.*?)</si>',x,re.S):
        ss.append(html.unescape(''.join(re.findall(r'<t[^>]*>(.*?)</t>',si,re.S))))
wb=z.read('xl/workbook.xml').decode('utf8'); names=re.findall(r'<sheet [^>]*name="([^"]+)"',wb)
sheets=sorted([n for n in z.namelist() if n.startswith('xl/worksheets/sheet')],key=lambda s:int(re.findall(r'\d+',s)[-1]))
for nm,sh in zip(names,sheets):
    print('=====',nm)
    x=z.read(sh).decode('utf8')
    for row in re.findall(r'<row[^>]*>(.*?)</row>',x,re.S):
        cells=[]
        for attrs,body in re.findall(r'<c([^>]*?)(?:/>|>(.*?)</c>)',row,re.S):
            v=re.findall(r'<v>(.*?)</v>',body or ''); t=re.findall(r't="(\w+)"',attrs)
            if t and t[0]=='s' and v: cells.append(ss[int(v[0])])
            elif t and t[0]=='inlineStr': cells.append(html.unescape(''.join(re.findall(r'<t[^>]*>(.*?)</t>',body,re.S))))
            elif v: cells.append(v[0])
            else: cells.append('')
        print(' | '.join(cells))
