#!/usr/bin/env python3
"""Fastest Python maze shortest-path solver (make.fun blind mini format).

Input: one or more mazes separated by exactly one empty line. Each
maze is R lines of C characters from {#, ., S, E}, exactly one S and
one E. Output: one integer per maze, the fewest 4-directional moves
from S to E, or -1 if unreachable.

I/O is deliberately tolerant because harnesses vary:
  - `main.py <input> <output>`  -> read/write those paths
  - `main.py <input>`           -> write to stdout
  - no args, /input/*.in exists -> write /output/<id>.out for each
  - otherwise                   -> stdin to stdout

Algorithm: bidirectional level BFS on a wall-padded byte grid,
expanding the smaller frontier, with exact meeting distances kept in
two int arrays. Open grids (no walls) are answered by Manhattan
distance. Standard library only, deterministic.
"""
import os
import sys

# Translate maze bytes to cell states: # -> 1 (wall), . S E -> 0 (open).
_TABLE = bytes(1 if i == 35 else 0 for i in range(256))


def _solve_one(block):
    """Shortest path length for one maze given as bytes (no blank lines)."""
    lines = block.split(b"\n")
    # Drop possible empty trailing lines from a final newline.
    while lines and not lines[-1]:
        lines.pop()
    if not lines:
        return -1
    rows = len(lines)
    cols = len(lines[0])
    if cols == 0:
        return -1

    # Locate S and E in the raw block.
    s_pos = block.find(b"S")
    e_pos = block.find(b"E")
    if s_pos < 0 or e_pos < 0:
        return -1
    stride = cols + 1  # including newline; valid if lines are uniform
    sr, sc = divmod(s_pos, stride)
    er, ec = divmod(e_pos, stride)
    if sc >= cols or ec >= cols:
        # Non-uniform line endings (e.g. \r\n): fall back to per-line scan.
        sr = sc = er = ec = -1
        for r, line in enumerate(lines):
            c = line.find(b"S")
            if c >= 0:
                sr, sc = r, c
            c = line.find(b"E")
            if c >= 0:
                er, ec = r, c
        if sr < 0 or er < 0:
            return -1

    manhattan = abs(sr - er) + abs(sc - ec)
    if manhattan == 1:
        return 1
    if block.find(b"#") < 0:
        return manhattan

    width = cols + 2
    # Padded grid: wall border around, states 0 open / 1 wall /
    # 2 visited-from-S / 3 visited-from-E.
    grid = bytearray(b"\x01" * width)
    border = b"\x01"
    for line in lines:
        grid += border
        grid += line[:cols].translate(_TABLE)
        if len(line) < cols:
            grid += b"\x01" * (cols - len(line))
        grid += border
    grid += b"\x01" * width

    start = (sr + 1) * width + sc + 1
    goal = (er + 1) * width + ec + 1
    size = len(grid)
    dist_s = [-1] * size
    dist_e = [-1] * size
    grid[start] = 2
    grid[goal] = 3
    dist_s[start] = 0
    dist_e[goal] = 0
    front_s = [start]
    front_e = [goal]
    level_s = 0
    level_e = 0
    w = width
    best = None

    while front_s and front_e:
        # Expand the smaller frontier by one level. First contact is
        # not necessarily optimal when levels are unbalanced, so keep
        # the best crossing found and stop only when the two frontier
        # depths can no longer beat it.
        if len(front_s) <= len(front_e):
            level_s += 1
            nxt = []
            append = nxt.append
            for idx in front_s:
                for nb in (idx - 1, idx + 1, idx - w, idx + w):
                    state = grid[nb]
                    if state == 0:
                        grid[nb] = 2
                        dist_s[nb] = level_s
                        append(nb)
                    elif state == 3:
                        cand = level_s + dist_e[nb]
                        if best is None or cand < best:
                            best = cand
                            if best == manhattan:
                                return best
            front_s = nxt
        else:
            level_e += 1
            nxt = []
            append = nxt.append
            for idx in front_e:
                for nb in (idx - 1, idx + 1, idx - w, idx + w):
                    state = grid[nb]
                    if state == 0:
                        grid[nb] = 3
                        dist_e[nb] = level_e
                        append(nb)
                    elif state == 2:
                        cand = level_e + dist_s[nb]
                        if best is None or cand < best:
                            best = cand
                            if best == manhattan:
                                return best
            front_e = nxt
        if best is not None and level_s + level_e >= best:
            return best
    return best if best is not None else -1


def solve_bytes(data):
    """Solve all mazes in input bytes; return output bytes."""
    data = data.replace(b"\r\n", b"\n").strip(b"\n")
    if not data.strip():
        return b""
    answers = [_solve_one(block) for block in data.split(b"\n\n")]
    return ("\n".join(map(str, answers)) + "\n").encode()


def main(argv):
    args = argv[1:]
    if len(args) >= 2:
        with open(args[0], "rb") as fh:
            out = solve_bytes(fh.read())
        with open(args[1], "wb") as fh:
            fh.write(out)
    elif len(args) == 1:
        with open(args[0], "rb") as fh:
            sys.stdout.buffer.write(solve_bytes(fh.read()))
    elif os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        if names:
            os.makedirs("/output", exist_ok=True)
            for name in names:
                with open(os.path.join("/input", name), "rb") as fh:
                    out = solve_bytes(fh.read())
                out_name = name[:-3] + ".out"
                with open(os.path.join("/output", out_name), "wb") as fh:
                    fh.write(out)
            return
        sys.stdout.buffer.write(solve_bytes(sys.stdin.buffer.read()))
    else:
        sys.stdout.buffer.write(solve_bytes(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main(sys.argv)
