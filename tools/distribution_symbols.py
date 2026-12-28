import re,struct,uuid
def symbol_map(stage):
 result={}
 for exe in stage.glob('*/*.exe'):
  pdb=stage/'Symbols'/exe.parent.name/exe.with_suffix('.pdb').name
  data=exe.read_bytes()
  matches=[m.start() for m in re.finditer(b'RSDS',data) if data[m.start()+24:].split(b'\0',1)[0].endswith(pdb.name.encode())]
  assert len(matches)==1,exe
  guid=data[matches[0]+4:matches[0]+20]
  age=struct.unpack_from('<I',data,matches[0]+20)[0]
  b=pdb.read_bytes()
  assert b.startswith(b'Microsoft C/C++ MSF 7.00')
  bs,_,_,size,_,mapping=struct.unpack_from('<6I',b,32)
  blocks=lambda n:(n+bs-1)//bs
  pages=struct.unpack_from('<%dI'%blocks(size),b,mapping*bs)
  directory=b''.join(b[i*bs:(i+1)*bs] for i in pages)
  count,first=struct.unpack_from('<2I',directory)
  index=struct.unpack_from('<I',directory,4*(1+count+blocks(first if first!=0xffffffff else 0)))[0]
  assert guid==b[index*bs+12:index*bs+28] and age==struct.unpack_from('<I',b,index*bs+8)[0],exe
  result[pdb.relative_to(stage).as_posix()]=str(uuid.UUID(bytes_le=guid))
 assert len(result)==5
 return result
