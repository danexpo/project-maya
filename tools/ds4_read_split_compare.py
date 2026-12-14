#!/usr/bin/env python3
"""Compare maya-ds4 --dump-logits raw little-endian float32 rows, bounded by one row.

KL is reference || candidate, in nats. --identical additionally requires byte equality;
ordinary comparisons report drift without inventing an acceptance threshold.
"""

import argparse
import array
import json
import math
from pathlib import Path
import sys


def compare(reference, candidate, vocab):
    row_bytes = vocab * 4
    size = reference.stat().st_size
    if vocab <= 0 or not size or size % row_bytes or candidate.stat().st_size != size:
        raise ValueError("nonempty files must have equal sizes and whole vocabulary rows")
    rows = size // row_bytes
    total_kl = max_kl = max_abs = 0.0
    agree = 0
    identical = True
    with reference.open("rb") as ref, candidate.open("rb") as cand:
        for row in range(rows):
            ab, bb = ref.read(row_bytes), cand.read(row_bytes)
            if len(ab) != row_bytes or len(bb) != row_bytes:
                raise ValueError("a logits file changed while being read")
            identical = identical and ab == bb
            a, b = array.array("f"), array.array("f")
            if a.itemsize != 4:
                raise ValueError("this Python's float array is not float32")
            a.frombytes(ab)
            b.frombytes(bb)
            if sys.byteorder != "little":
                a.byteswap()
                b.byteswap()
            if any(not math.isfinite(x) for x in a) or any(not math.isfinite(x) for x in b):
                raise ValueError(f"non-finite logits at row {row}")
            ma, mb = max(a), max(b)
            za = math.log(math.fsum(math.exp(x - ma) for x in a))
            zb = math.log(math.fsum(math.exp(x - mb) for x in b))
            kl = math.fsum(math.exp(x - ma - za) * ((x - ma - za) - (y - mb - zb))
                           for x, y in zip(a, b))
            total_kl += kl
            max_kl = max(max_kl, kl)
            max_abs = max(max_abs, max(abs(x - y) for x, y in zip(a, b)))
            agree += a.index(ma) == b.index(mb)
    return dict(rows=rows, vocab=vocab, identical=identical, kl_mean=total_kl / rows,
                kl_max=max_kl, top1_agreement=agree / rows, max_abs=max_abs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--vocab", required=True, type=int)
    parser.add_argument("--identical", action="store_true")
    args = parser.parse_args()
    try:
        result = compare(args.reference, args.candidate, args.vocab)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(args.identical and not result["identical"])


if __name__ == "__main__":
    sys.exit(main())
