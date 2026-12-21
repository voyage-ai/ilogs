"""Zip-only shortest path through literal gaps left by the shipped GB copy parser."""
import math

import numpy as np
from numba import njit

BLOCK = 16384
WINDOW = 2048
MAX_MATCH = 96
MENU = (6, 8, 12, 16, 24, 32, 48, 64)


@njit
def seed(x, i, mask):
    h = np.uint64(1469598103934665603)
    for k in range(6):
        h = (h ^ np.uint64(x[i + k])) * np.uint64(1099511628211)
    return int((h ^ (h >> np.uint64(29))) & np.uint64(mask))


@njit
def exact_length(x, i, j, end):
    if not 0 <= j < i:
        return 0
    n = 0
    cap = min(MAX_MATCH, end - i)
    while n < cap and x[i + n] == x[j + n]:
        n += 1
    return n


@njit
def remember(x, i, table, singles):
    if i + 6 <= len(x):
        table[seed(x, i, len(table) - 1)] = i
    singles[x[i]] = i


@njit
def price_edge(length, distance, aligned, repeat, cost, pos, best, best_l, best_j):
    # Archive-wide copies already code lengths, target gaps and distances in three LZMA streams.
    address = 10.0 if aligned else 8.0 + 0.80 * math.log2(1 + distance)
    if repeat:
        address -= 2.0
    value = address + 0.8 * math.log2(1 + length) + cost[pos + length]
    if value < best:
        return value, length, pos - distance
    return best, best_l, best_j


@njit
def plan(x, keep, anchors, lam, opening, table_bits=21, prices=None):
    table = np.full(1 << table_bits, -1, np.int32)
    singles = np.full(int(x.max()) + 1, -1, np.int32)
    last2 = np.full(1 << 17, -1, np.int32)
    sources = np.empty((BLOCK,4), np.int32)
    lengths = np.empty((BLOCK,4), np.int16)
    drafter = np.empty(BLOCK, np.int32)
    literal = np.empty(BLOCK, np.float64)
    cost = np.empty((2,BLOCK+1), np.float64)
    take = np.empty((2,BLOCK), np.int16)
    origin = np.empty((2,BLOCK), np.int32)
    result = np.empty((max(128,2*len(anchors)),3),np.int64)
    left=0
    left_dist=0
    num=0
    extra=short=bridges=0
    for index in range(len(anchors)+1):
        has_next = index < len(anchors)
        stop = anchors[index,0] if has_next else len(x)
        right_dist = stop - anchors[index,1] if has_next else 0
        for begin in range(left,stop,BLOCK):
            end=min(stop,begin+BLOCK)
            m=end-begin
            tiny = stop-left<=8 and left_dist>0 and right_dist>0
            for t in range(m):
                i = begin+t
                h = ((int(x[i-2])*1000003 ^ int(x[i-1])) & (len(last2)-1)) if t>=2 else 0
                p = last2[h] if t>=2 else -1
                drafter[t] = p if (p>=begin+2 and i-p<=WINDOW and x[p-2]==x[i-2] and x[p-1]==x[i-1]) else -1
                if t>=2: last2[h]=i
                sources[t,0]=table[seed(x,i,len(table)-1)] if i+6<=end else -1
                sources[t,1]=i-left_dist if left_dist and i-left<=128 else -1
                sources[t,2]=i-right_dist if right_dist and stop-i<=128 else -1
                sources[t,3]=singles[x[i]] if tiny else -1
                for c in range(4):
                    j=sources[t,c]
                    if c>0 and j==sources[t,0]:
                        # Preserve the cheaper quotation for a repeated diagonal.
                        if c<3: lengths[t,0]=0
                    lengths[t,c]=exact_length(x,i,j,end)
                remember(x,i,table,singles)
            # Ordinary replay pays one round for a verified draft prefix and its first miss.
            # Share that round over committed positions. The surrogate caps extra rows at three.
            t=0
            while t<m:
                p=drafter[t]
                hits=0
                while p>=0 and hits<3 and t+hits<m and x[begin+t+hits]==x[p+hits]:
                    hits+=1
                advance=min(m-t,hits+1)
                for k in range(advance):
                    bits = (0.70 if k<hits else 4.5) if prices is None else prices[begin+t+k]
                    literal[t+k]=bits + lam/advance
                t+=advance
            # The following mandatory anchor opens a hole only if the last choice was a literal.
            cost[0,m]=opening if has_next and end==stop else 0.0
            cost[1,m]=0.0
            for t in range(m-1,-1,-1):
                best=1e30;best_l=0;best_j=-1
                for c in range(4):
                    n=lengths[t,c]; j=sources[t,c]
                    aligned=c==1 or c==2
                    if n==0 or (n<6 and not tiny and not aligned): continue
                    dist=begin+t-j
                    for k in MENU:
                        if k>=n: break
                        best,best_l,best_j=price_edge(k,dist,aligned,tiny,cost[1],t,best,best_l,best_j)
                    best,best_l,best_j=price_edge(n,dist,aligned,tiny,cost[1],t,best,best_l,best_j)
                ordinary=literal[t]+cost[0,t+1]
                for state in range(2):
                    copy=best+(opening if state==0 else 0.0)
                    if copy<ordinary:
                        cost[state,t]=copy;take[state,t]=best_l;origin[state,t]=begin+best_j
                    else:
                        cost[state,t]=ordinary;take[state,t]=0;origin[state,t]=-1
            t=0
            state=int(begin==left and left_dist>0)
            while t<m:
                n=take[state,t]
                if not n: state=0;t+=1;continue
                if num==len(result):
                    larger=np.empty((2*num,3),np.int64);larger[:num]=result;result=larger
                result[num,0]=begin+t;result[num,1]=origin[state,t];result[num,2]=n
                keep[begin+t:begin+t+n]=False
                num+=1; extra+=n; short+=int(n<6); bridges+=int(tiny)
                t+=n;state=1
        if has_next:
            i,j,n=anchors[index]
            if num==len(result):
                larger=np.empty((2*num,3),np.int64);larger[:num]=result;result=larger
            result[num,0]=i;result[num,1]=j;result[num,2]=n;num+=1
            for k in range(i,i+n): remember(x,k,table,singles)
            left=i+n;left_dist=i-j
    return result[:num],extra,short,bridges
