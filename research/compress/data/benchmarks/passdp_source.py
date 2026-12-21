"""A source rank in a copy instruction. History and prior copies determine all candidate sources."""
import struct
import time
import zlib

import numpy as np
from numba import njit

from ilogs import dedup
from ilogs.vllm_coder import _varint,_read_varint

MAGIC=b"IDR1"
MASK=(1<<18)-1


@njit
def remember(x,p,two,one):
    if p>=2:
        key=(int(x[p-2])*1000003 ^ int(x[p-1])) & MASK
        two[key]=p
    if p: one[int(x[p-1]) & MASK]=p


@njit
def candidates(x,i,prev,two,one,out):
    for k in range(3):out[k]=i-prev[k] if prev[k]>0 else -1
    out[3]=prev[3]
    out[4]=prev[4]
    out[5]=two[(int(x[i-2])*1000003 ^ int(x[i-1]))&MASK] if i>=2 else -1
    out[6]=one[int(x[i-1])&MASK] if i else -1


@njit
def update(prev,i,j,n):
    d=i-j
    if d!=prev[0]:
        if d!=prev[1]:prev[2]=prev[1]
        prev[1]=prev[0];prev[0]=d
    prev[3]=j;prev[4]=j+n


@njit
def rank_sources(x,cp):
    two=np.full(MASK+1,-1,np.int32);one=two.copy()
    prev=np.full(5,-1,np.int64);choices=np.empty(7,np.int64)
    modes=np.full(len(cp),7,np.uint8);dist=np.empty(len(cp),np.int64)
    count=p=0
    for k in range(len(cp)):
        i,j,n=cp[k]
        while p<i:remember(x,p,two,one);p+=1
        candidates(x,i,prev,two,one,choices)
        for mode in range(7):
            q=choices[mode]
            if not 0<=q<i:continue
            a=0
            if q!=j:
                while a<n and x[q+a]==x[i+a]:a+=1
                if a<n:continue
            j=q;modes[k]=mode;break
        if modes[k]==7:dist[count]=i-j;count+=1
        update(prev,i,j,n)
    return modes,dist[:count]


@njit
def restore(res,cp,modes,esc,total):
    x=np.empty(total,np.int32)
    two=np.full(MASK+1,-1,np.int32);one=two.copy()
    prev=np.full(5,-1,np.int64);choices=np.empty(7,np.int64)
    p=lit=code=0
    for k in range(len(cp)):
        i,_,n=cp[k]
        if i<p or n<=0 or i+n>total: raise ValueError("invalid target range")
        while p<i:
            if lit>=len(res): raise ValueError("missing literal")
            x[p]=res[lit];remember(x,p,two,one);lit+=1;p+=1
        mode=modes[k]
        if mode<7:
            candidates(x,i,prev,two,one,choices);j=choices[mode]
        elif mode==7 and code<len(esc):
            j=i-esc[code];code+=1
        else:raise ValueError("invalid source mode")
        if not 0<=j<i:raise ValueError("copy source unavailable")
        for a in range(n):
            x[p]=x[j+a];remember(x,p,two,one);p+=1
        update(prev,i,j,n)
    if total-p!=len(res)-lit or code!=len(esc):raise ValueError("invalid stream tail")
    x[p:]=res[lit:]
    return x


@njit
def varints(a):
    out=np.empty(10*len(a),np.uint8);p=0
    for value in a:
        while value>=128:
            out[p]=(value & 127)|128;p+=1;value>>=7
        out[p]=value;p+=1
    return out[:p]


@njit
def unvarints(a):
    out=np.empty(len(a),np.int64);p=v=s=0
    for b in a:
        v|=np.int64(b&127)<<s
        if b<128:out[p]=v;p+=1;v=s=0
        else:
            s+=7
            if s>56:raise ValueError("oversized integer")
    if s:raise ValueError("unfinished integer")
    return out[:p]


def pack(x,cp):
    modes,esc=rank_sources(x,cp)
    gap=cp[:,0]-np.r_[0,cp[:-1,0]+cp[:-1,2]] if len(cp) else np.empty(0,np.int64)
    cols=[varints(gap),varints(cp[:,2]),modes,varints(esc)]
    parts=[dedup._lz(col.tobytes()) for col in cols]
    return b"".join(bytes(_varint(len(p)))+p for p in parts),np.bincount(modes,minlength=8).tolist()


def open_wire(data):
    parts=[];p=0
    for _ in range(4):
        n,p=_read_varint(data,p)
        if p+n>len(data):raise ValueError("truncated column")
        parts.append(np.frombuffer(dedup._unlz(bytes(data[p:p+n])),np.uint8));p+=n
    if p!=len(data):raise ValueError("trailing source data")
    gaps,lens=unvarints(parts[0]),unvarints(parts[1]);modes=parts[2];esc=unvarints(parts[3])
    if len(gaps)!=len(lens) or len(gaps)!=len(modes):raise ValueError("invalid copy counts")
    cp=np.zeros((len(lens),3),np.int64)
    if len(lens):
        cp[:,0]=np.cumsum(gaps)+np.r_[0,np.cumsum(lens[:-1])]
        cp[:,1]=cp[:,0]-1
        cp[:,2]=lens
    return cp,modes,esc


def decompress(coder, blob, original, archive):
    from unittest.mock import patch
    if not blob.startswith(MAGIC):
        return original(coder, blob)
    saved={}
    def decode_columns(payload):
        cp,saved["mode"],saved["esc"]=open_wire(payload)
        return cp
    def expand(res, cp, total):
        return restore(np.asarray(res,np.int32),cp,saved["mode"],saved["esc"],total)
    with patch.object(dedup,"decode_copies_cols",decode_columns),patch.object(archive,"expand",expand):
        return original(coder,archive.AMAGIC+blob[4:])
