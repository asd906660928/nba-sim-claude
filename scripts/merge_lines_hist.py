#!/usr/bin/env python3
"""Git merge driver for data/raw/lines_hist.csv (registered by scripts/commit_state.sh, selected by .gitattributes).

The file is append-only: the daily post-game step adds yesterday's lines and the back-test back-fills older dates,
so two runs that start from the same commit both append rows and a plain text merge conflicts at the end of the file.
This driver keeps the header, every row of the current side in order, then the other side's rows for (date, game)
pairs not seen yet. On a repeated pair the current side wins; during a rebase that is the branch head, i.e. the
version already pushed.

    merge_lines_hist.py %O %A %B      (base, current, other; the result is written over %A)
"""
import sys


def _lines(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().splitlines()
    except FileNotFoundError:
        return []


def merge(current, other):
    header, rows, seen = None, [], set()
    for ln in current + other:
        if not ln.strip():
            continue
        if ln.startswith("date|"):
            header = header or ln
            continue
        key = tuple(ln.split("|")[:2])
        if key not in seen:
            seen.add(key)
            rows.append(ln)
    return ([header] if header else []) + rows


def main(argv):
    if len(argv) != 4:
        sys.stderr.write("usage: merge_lines_hist.py BASE CURRENT OTHER\n")
        return 2
    _, _base, current, other = argv
    out = merge(_lines(current), _lines(other))
    with open(current, "w", encoding="utf-8") as f:
        f.write("".join(ln + "\n" for ln in out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
