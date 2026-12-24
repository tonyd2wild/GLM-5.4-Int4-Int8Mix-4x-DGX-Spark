"""List the GPU architectures inside NVIDIA fat binaries of ELF .so files.
usage: fatarch.py FILE.so ... | --tar LAYER.tar.gz REGEX"""
import sys,struct,re,tarfile,collections,mmap
MAGIC=struct.pack('<I',0xBA55ED50)
def archs(buf):
    out=collections.Counter(); pos=0; n=len(buf)
    while True:
        i=buf.find(MAGIC,pos)
        if i<0: break
        pos=i+4
        if i+16>n: break
        _,ver,hs,size=struct.unpack_from('<IHHQ',buf,i)
        if hs!=16 or size>n-i: continue
        p=i+16; end=i+16+size
        while p+64<=end:
            kind,v,ehs,esz=struct.unpack_from('<HHIQ',buf,p)
            if kind not in(1,2,0x10,0x12,0x13,0x15) or ehs<32 or ehs>4096: break
            arch,=struct.unpack_from('<I',buf,p+28)
            out[({1:'ptx',2:'elf'}.get(kind,'k%d'%kind),arch)]+=1
            p+=ehs+esz
        pos=max(pos,min(end,n))
    return out
def show(name,buf):
    c=archs(buf); d=collections.defaultdict(list)
    for (k,a),m in sorted(c.items()): d[k].append(f"{a}x{m}")
    print(name, {k:' '.join(v) for k,v in d.items()} or 'no fatbin', flush=True)
if sys.argv[1]=='--tar':
    rx=re.compile(sys.argv[3])
    with tarfile.open(sys.argv[2],'r|gz') as t:
        for m in t:
            if m.isfile() and rx.search(m.name): show(m.name.split('dist-packages/')[-1],t.extractfile(m).read())
else:
    for f in sys.argv[1:]: show(f.split('dist-packages/')[-1],open(f,'rb').read())
