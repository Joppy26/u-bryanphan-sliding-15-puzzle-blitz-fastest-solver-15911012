"""Sliding 15-Puzzle Blitz: exact fastest solver.

Exact bucketed A*: a board is answered only when the goal state is popped
from the lowest-f bucket, so every answer is proven optimal.  No beam, no
bound inflation, no guessing.

Heuristic: Manhattan distance plus the maximum, over four disjoint 5-5-5
tile partitions, of additive pattern-database (PDB) deltas.  Each group
table is indexed by the blank position and the five group tile positions
(six nibbles, blank least significant) and stores the exact abstract cost
of bringing those tiles home -- blank moves through other tiles are free,
group tile moves cost 1 -- minus the group's Manhattan distance.  Because
the three groups of a partition are disjoint, Manhattan plus their three
deltas is an admissible lower bound, and so is the maximum over the four
partitions.

Only four physical tables (A, C, D, F) are stored in table.txt; the eleven
group instances reuse them under board symmetries (mirror, transpose,
rotations).  The coordinate transform listed per group is applied to the
blank and tile positions before indexing.  Tables are nibble-packed,
LZMA-compressed and base64-encoded in table.txt beside this file.

Deterministic, Python 3.13 standard library only, no network.
"""
import base64
import lzma
import os
import sys
from operator import itemgetter

# Board packed into one int: cell i occupies bits 4i..4i+3, 0 is the blank.
# Goal: tiles 1..15 in cells 0..14, blank in cell 15.
GOAL = sum(tile << (4 * (tile - 1)) for tile in range(1, 16))

IDENTITY = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)

# Eleven group instances: (table key, coordinate transform, tiles in
# table order).  The four partitions are the group triples (0, 1, 2),
# (3, 4, 5), (6, 7, 8) and (9, 4, 10); group 4 serves two partitions.
GROUPS = [
    ("A", IDENTITY, (1, 2, 5, 6, 9)),
    ("A", (3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12), (4, 3, 8, 7, 12)),
    ("C", IDENTITY, (10, 11, 13, 14, 15)),
    ("D", IDENTITY, (1, 2, 3, 14, 15)),
    ("C", (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), (7, 11, 4, 8, 12)),
    ("C", (15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0), (10, 6, 13, 9, 5)),
    ("C", (12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3), (6, 7, 1, 2, 3)),
    ("F", (12, 8, 4, 0, 13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3), (4, 8, 12, 11, 15)),
    ("A", (12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3), (13, 14, 9, 10, 5)),
    ("A", (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), (1, 5, 2, 6, 3)),
    ("A", (3, 7, 11, 15, 2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12), (13, 9, 14, 10, 15)),
]


def load_tables():
    """Decode table.txt into the four 16^6-entry delta tables.

    Layout: base64 text of LZMA-compressed nibble-packed deltas, tables
    A, C, D, F back to back.  Each delta fits a nibble, so expanding the
    packed bytes through two translate tables (high and low nibble) and
    interleaving them with slice assignment rebuilds one byte per entry.
    The tables are returned as memoryview slices: no per-table copies,
    and tab[index] still returns an int.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        packed = lzma.decompress(base64.b64decode(fh.read()))
    hi = bytes(b >> 4 for b in range(256))
    lo = bytes(b & 15 for b in range(256))
    out = bytearray(len(packed) * 2)
    out[0::2] = packed.translate(hi)
    out[1::2] = packed.translate(lo)
    n = 1 << 24  # 16^6 entries per table
    view = memoryview(out)
    return {
        "A": view[0:n],
        "C": view[n:2 * n],
        "D": view[2 * n:3 * n],
        "F": view[3 * n:4 * n],
    }


def manhattan(cell, tile):
    """Manhattan distance of tile (home cell tile-1) sitting in cell."""
    home = tile - 1
    return abs(cell // 4 - home // 4) + abs(cell % 4 - home % 4)


def build_transitions():
    """Precompute every blank move with its incremental heuristic deltas.

    TRANS[blank] is a tuple of moves; each move is
    (neighbour, clear_mask, blank_shift, neighbour_shift, by_tile) where
    by_tile[t] = (manhattan_delta, index_delta_group0, ..., group10) for
    sliding tile t from neighbour into blank.  A group index digit order
    is blank, tile0, ..., tile4 at shifts 0, 4, ..., 20, so a move only
    changes the blank digit and, when the moved tile belongs to the
    group, that tile's digit.  Child indices are then one addition each.
    """
    neighbours = []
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
        neighbours.append(tuple(ns))

    trans = []
    for blank in range(16):
        moves = []
        for nb in neighbours[blank]:
            by_tile = [None] * 16
            for t in range(1, 16):
                md = manhattan(blank, t) - manhattan(nb, t)
                deltas = []
                for _key, coord, tiles in GROUPS:
                    d = coord[nb] - coord[blank]  # blank digit
                    if t in tiles:
                        j = tiles.index(t)
                        d += (coord[blank] - coord[nb]) << (4 * (j + 1))
                    deltas.append(d)
                by_tile[t] = (md, *deltas)
            moves.append((nb, ~(15 << (4 * nb)), 4 * blank, 4 * nb, tuple(by_tile)))
        trans.append(tuple(moves))
    return trans


def group_index(coord, tiles, pos, blank):
    """Initial table index for one group from tile positions pos."""
    idx = coord[blank]
    shift = 4
    for t in tiles:
        idx |= coord[pos[t]] << shift
        shift += 4
    return idx


def solve_board(board, tables, trans):
    """Exact minimum number of slides for one 16-cell board."""
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    blank = pos[0]
    manh = sum(manhattan(pos[t], t) for t in range(1, 16))

    state = 0
    for i, t in enumerate(board):
        state |= t << (4 * i)
    if state == GOAL:
        return 0

    # Unrolled group indices and tables: the child loop below is the hot
    # path, so everything it needs lives in locals.
    i0 = group_index(GROUPS[0][1], GROUPS[0][2], pos, blank)
    i1 = group_index(GROUPS[1][1], GROUPS[1][2], pos, blank)
    i2 = group_index(GROUPS[2][1], GROUPS[2][2], pos, blank)
    i3 = group_index(GROUPS[3][1], GROUPS[3][2], pos, blank)
    i4 = group_index(GROUPS[4][1], GROUPS[4][2], pos, blank)
    i5 = group_index(GROUPS[5][1], GROUPS[5][2], pos, blank)
    i6 = group_index(GROUPS[6][1], GROUPS[6][2], pos, blank)
    i7 = group_index(GROUPS[7][1], GROUPS[7][2], pos, blank)
    i8 = group_index(GROUPS[8][1], GROUPS[8][2], pos, blank)
    i9 = group_index(GROUPS[9][1], GROUPS[9][2], pos, blank)
    i10 = group_index(GROUPS[10][1], GROUPS[10][2], pos, blank)

    tab0 = tables["A"]
    tab1 = tables["A"]
    tab2 = tables["C"]
    tab3 = tables["D"]
    tab4 = tables["C"]
    tab5 = tables["C"]
    tab6 = tables["C"]
    tab7 = tables["F"]
    tab8 = tables["A"]
    tab9 = tables["A"]
    tab10 = tables["A"]

    def heuristic(m, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10):
        return m + max(
            tab0[a0] + tab1[a1] + tab2[a2],
            tab3[a3] + tab4[a4] + tab5[a5],
            tab6[a6] + tab7[a7] + tab8[a8],
            tab9[a9] + tab4[a4] + tab10[a10],
        )

    h = heuristic(manh, i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10)

    # Bucketed A*: buckets[f] holds nodes with that f.  Within a bucket,
    # sort descending by h and pop from the end, so the smallest h (the
    # deepest node) expands first.  f only moves forward; the first time
    # the goal is popped its g is the proven optimum.
    buckets = [[] for _ in range(160)]
    buckets[h].append((h, state, blank, manh,
                        i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10))
    best = {state: 0}
    best_get = best.get
    f = h
    while True:
        bucket = buckets[f]
        if not bucket:
            f += 1
            continue
        bucket.sort(key=itemgetter(0), reverse=True)
        while bucket:
            hh, state, blank, manh, i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10 = bucket.pop()
            g = f - hh
            if best_get(state, 999) < g:
                continue  # stale entry, a cheaper path is known
            if state == GOAL:
                return g
            ng = g + 1
            for nb, clear, shb, shn, by_tile in trans[blank]:
                t = (state >> shn) & 15
                ns = state & clear | (t << shb)
                if best_get(ns, 999) <= ng:
                    continue
                best[ns] = ng
                md, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10 = by_tile[t]
                n0 = i0 + d0
                n1 = i1 + d1
                n2 = i2 + d2
                n3 = i3 + d3
                n4 = i4 + d4
                n5 = i5 + d5
                n6 = i6 + d6
                n7 = i7 + d7
                n8 = i8 + d8
                n9 = i9 + d9
                n10 = i10 + d10
                # Heuristic inlined: this runs once per generated child,
                # so it avoids a function call on the hot path.  Same
                # value as heuristic() above.
                nh = manh + md + max(
                    tab0[n0] + tab1[n1] + tab2[n2],
                    tab3[n3] + tab4[n4] + tab5[n5],
                    tab6[n6] + tab7[n7] + tab8[n8],
                    tab9[n9] + tab4[n4] + tab10[n10],
                )
                buckets[ng + nh].append((nh, ns, nb, manh + md,
                                          n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10))
        f += 1


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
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
        with open(os.path.join(output_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
