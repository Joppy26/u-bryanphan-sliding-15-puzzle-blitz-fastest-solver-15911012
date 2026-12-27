"""Sliding 15-Puzzle Blitz: exact fastest solver.

Method: bucketed A* (exact search; a board is answered only when the goal
state is popped from the lowest-f bucket, so the answer is proven optimal).
The heuristic is Manhattan distance plus the maximum, over four disjoint
5-5-5 tile partitions, of additive pattern-database deltas.  Each group
table stores, for the blank position and the five group tile positions, the
exact abstract cost of bringing those tiles home (blank moves through other
tiles are free, group tile moves cost 1) minus the group's Manhattan
distance.  Four tables are stored in table.txt (nibble-packed, LZMA,
base64); the eleven group instances used by the four partitions reuse those
tables under board symmetries (mirror / transpose / rotation), with the
coordinate transform applied to blank and tile positions.
Deterministic, Python 3.13 standard library only.
"""
import base64
import lzma
import os
import sys
from operator import itemgetter

GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))

# (table key, coordinate transform, tiles in table order)
GROUPS = [
    ("A", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), (1, 2, 5, 6, 9)),
    ("A", (3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12), (4, 3, 8, 7, 12)),
    ("C", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), (10, 11, 13, 14, 15)),
    ("D", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), (1, 2, 3, 14, 15)),
    ("C", (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), (7, 11, 4, 8, 12)),
    ("C", (15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0), (10, 6, 13, 9, 5)),
    ("C", (12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3), (6, 7, 1, 2, 3)),
    ("F", (12, 8, 4, 0, 13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3), (4, 8, 12, 11, 15)),
    ("A", (12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3), (13, 14, 9, 10, 5)),
    ("A", (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), (1, 5, 2, 6, 3)),
    ("A", (3, 7, 11, 15, 2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12), (13, 9, 14, 10, 15)),
]
# partitions are group triples (0,1,2), (3,4,5), (6,7,8), (9,4,10)


def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        packed = lzma.decompress(base64.b64decode(fh.read()))
    hi = bytes(b >> 4 for b in range(256))
    lo = bytes(b & 15 for b in range(256))
    out = bytearray(len(packed) * 2)
    out[0::2] = packed.translate(hi)
    out[1::2] = packed.translate(lo)
    n = 1 << 24
    view = memoryview(out)
    return {
        "A": view[0:n],
        "C": view[n:2 * n],
        "D": view[2 * n:3 * n],
        "F": view[3 * n:4 * n],
    }


def build_transitions():
    neigh = []
    for p in range(16):
        r, c = p // 4, p % 4
        ns = []
        if r > 0:
            ns.append(p - 4)
        if r < 3:
            ns.append(p + 4)
        if c > 0:
            ns.append(p - 1)
        if c < 3:
            ns.append(p + 1)
        neigh.append(tuple(ns))
    trans = []
    for blank in range(16):
        lst = []
        for nb in neigh[blank]:
            by_tile = [None] * 16
            for t in range(1, 16):
                md = (abs(blank // 4 - (t - 1) // 4) + abs(blank % 4 - (t - 1) % 4)) - (
                    abs(nb // 4 - (t - 1) // 4) + abs(nb % 4 - (t - 1) % 4)
                )
                deltas = []
                for _key, coord, tiles in GROUPS:
                    # table index digits, least significant first:
                    # blank, tile0, tile1, tile2, tile3, tile4
                    d = coord[nb] - coord[blank]
                    if t in tiles:
                        j = tiles.index(t)
                        d += (coord[blank] - coord[nb]) << (4 * (j + 1))
                    deltas.append(d)
                by_tile[t] = (md, *deltas)
            lst.append((nb, ~(15 << (4 * nb)), 4 * blank, 4 * nb, tuple(by_tile)))
        trans.append(tuple(lst))
    return trans


def solve_board(board,tables,TRANS):
    pos=[0]*16
    for i,t in enumerate(board): pos[t]=i
    blank=pos[0]
    manh=0
    for t in range(1,16):
        p=pos[t]; manh+=abs(p//4-(t-1)//4)+abs(p%4-(t-1)%4)
    coord0=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    i0=coord0[blank]|(coord0[pos[1]]<<4)|(coord0[pos[2]]<<8)|(coord0[pos[5]]<<12)|(coord0[pos[6]]<<16)|(coord0[pos[9]]<<20)
    coord1=(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)
    i1=coord1[blank]|(coord1[pos[4]]<<4)|(coord1[pos[3]]<<8)|(coord1[pos[8]]<<12)|(coord1[pos[7]]<<16)|(coord1[pos[12]]<<20)
    coord2=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    i2=coord2[blank]|(coord2[pos[10]]<<4)|(coord2[pos[11]]<<8)|(coord2[pos[13]]<<12)|(coord2[pos[14]]<<16)|(coord2[pos[15]]<<20)
    coord3=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    i3=coord3[blank]|(coord3[pos[1]]<<4)|(coord3[pos[2]]<<8)|(coord3[pos[3]]<<12)|(coord3[pos[14]]<<16)|(coord3[pos[15]]<<20)
    coord4=(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
    i4=coord4[blank]|(coord4[pos[7]]<<4)|(coord4[pos[11]]<<8)|(coord4[pos[4]]<<12)|(coord4[pos[8]]<<16)|(coord4[pos[12]]<<20)
    coord5=(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0)
    i5=coord5[blank]|(coord5[pos[10]]<<4)|(coord5[pos[6]]<<8)|(coord5[pos[13]]<<12)|(coord5[pos[9]]<<16)|(coord5[pos[5]]<<20)
    coord6=(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3)
    i6=coord6[blank]|(coord6[pos[6]]<<4)|(coord6[pos[7]]<<8)|(coord6[pos[1]]<<12)|(coord6[pos[2]]<<16)|(coord6[pos[3]]<<20)
    coord7=(12, 8, 4, 0, 13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3)
    i7=coord7[blank]|(coord7[pos[4]]<<4)|(coord7[pos[8]]<<8)|(coord7[pos[12]]<<12)|(coord7[pos[11]]<<16)|(coord7[pos[15]]<<20)
    coord8=(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3)
    i8=coord8[blank]|(coord8[pos[13]]<<4)|(coord8[pos[14]]<<8)|(coord8[pos[9]]<<12)|(coord8[pos[10]]<<16)|(coord8[pos[5]]<<20)
    coord9=(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
    i9=coord9[blank]|(coord9[pos[1]]<<4)|(coord9[pos[5]]<<8)|(coord9[pos[2]]<<12)|(coord9[pos[6]]<<16)|(coord9[pos[3]]<<20)
    coord10=(3, 7, 11, 15, 2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12)
    i10=coord10[blank]|(coord10[pos[13]]<<4)|(coord10[pos[9]]<<8)|(coord10[pos[14]]<<12)|(coord10[pos[10]]<<16)|(coord10[pos[15]]<<20)
    state=0
    for i,t in enumerate(board): state|=t<<(4*i)
    if state==GOAL: return 0
    tab0=tables['A']
    tab1=tables['A']
    tab2=tables['C']
    tab3=tables['D']
    tab4=tables['C']
    tab5=tables['C']
    tab6=tables['C']
    tab7=tables['F']
    tab8=tables['A']
    tab9=tables['A']
    tab10=tables['A']
    h=manh+max(tab0[i0]+tab1[i1]+tab2[i2],tab3[i3]+tab4[i4]+tab5[i5],tab6[i6]+tab7[i7]+tab8[i8],tab9[i9]+tab4[i4]+tab10[i10])
    buckets=[[] for _ in range(160)]
    buckets[h].append((h,state,blank,manh,i0,i1,i2,i3,i4,i5,i6,i7,i8,i9,i10))
    best={state:0}; f=h
    while True:
        bucket=buckets[f]
        if not bucket:
            f+=1; continue
        bucket.sort(key=itemgetter(0), reverse=True)
        while bucket:
            hh,state,blank,manh,i0,i1,i2,i3,i4,i5,i6,i7,i8,i9,i10=bucket.pop()
            g=f-hh
            if best.get(state,999)<g: continue
            if state==GOAL: return g
            ng=g+1
            for nb,clear,shb,shn,by_tile in TRANS[blank]:
                t=(state>>shn)&15
                ns=state & clear | (t<<shb)
                if best.get(ns,999)<=ng: continue
                best[ns]=ng
                md,d0,d1,d2,d3,d4,d5,d6,d7,d8,d9,d10=by_tile[t]
                n0=i0+d0
                n1=i1+d1
                n2=i2+d2
                n3=i3+d3
                n4=i4+d4
                n5=i5+d5
                n6=i6+d6
                n7=i7+d7
                n8=i8+d8
                n9=i9+d9
                n10=i10+d10
                nmanh=manh+md
                nh=nmanh+max(tab0[n0]+tab1[n1]+tab2[n2],tab3[n3]+tab4[n4]+tab5[n5],tab6[n6]+tab7[n7]+tab8[n8],tab9[n9]+tab4[n4]+tab10[n10])
                buckets[ng+nh].append((nh,ns,nb,nmanh,n0,n1,n2,n3,n4,n5,n6,n7,n8,n9,n10))
        f+=1


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    try:
        names = [n for n in os.listdir(input_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(input_dir, name), "rb") as fh:
            data = fh.read()
    else:
        name = None
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    tables = load_tables()
    trans = build_transitions()
    answers = []
    for i in range(0, len(nums) - 15, 16):
        answers.append(str(solve_board(nums[i:i + 16], tables, trans)))
    text = "\n".join(answers) + ("\n" if answers else "")
    if name is not None:
        os.makedirs(output_dir, exist_ok=True)
        out_name = name[:-3] + ".out"
        with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
