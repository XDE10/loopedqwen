"""Build a deterministic Python output-prediction pilot with held-out programs."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
from textwrap import dedent


# Only these repository-owned programs are executed. Random values are integers.
PROGRAMS = {
    "train": {
        "accumulate": """
            total = k
            for i, n in enumerate(a):
                total += (i + 1) * (n % 5)
            print(total)
        """,
        "slice_replace": """
            b = a[:]
            b[1:3] = [k, a[-1], k]
            print(sum(b[::2]) - sum(b[1::2]))
        """,
        "two_registers": """
            x, y = k, 1
            for n in a:
                x, y = y + n, (x + y) % 11
            print(x - y)
        """,
        "bucket_counts": """
            d = {}
            for n in a:
                r = n % k
                d[r] = d.get(r, 0) + 1
            print(sum(v * v for v in d.values()))
        """,
        "filter_scan": """
            b = [k]
            for n in a:
                if (b[-1] + n) % 2:
                    b.append(n)
            print(sum(b))
        """,
        "rolling_pair": """
            b = [k] + a
            print(sum(abs(x - y) for x, y in zip(b, b[1:])))
        """,
    },
    "eval": {
        "pop_insert": """
            b = a[:]
            for i in range(k):
                b.insert(1, b.pop())
            print(b[0] + 2 * b[2] - b[-1])
        """,
        "prefix_max": """
            m, s = k, 0
            for n in a:
                m = max(m, n)
                s += m - n
            print(s)
        """,
        "stack_cancel": """
            b = [k]
            for n in a:
                if b and (b[-1] + n) % 3 == 0:
                    b.pop()
                else:
                    b.append(n)
            print(sum(b))
        """,
        "indirect_index": """
            j = k % len(a)
            for i in range(len(a)):
                j = (j + a[j] + 1) % len(a)
            print(10 * j + a[j])
        """,
        "alternating_fold": """
            s = k
            for n in reversed(a):
                s = n - s
            print(s)
        """,
        "group_runs": """
            last, s = k % 3, 0
            for i, n in enumerate(a):
                if n % 3 != last:
                    s += i + 1
                last = n % 3
            print(s)
        """,
    },
}


def build(split, per_family, seed):
    rows = []
    for family, body in PROGRAMS[split].items():
        rng = random.Random(f"{seed}/{split}/{family}")
        for idx in range(per_family):
            values = [rng.randint(0, 9) for _ in range(rng.randint(5, 9))]
            program = f"a = {values}\nk = {rng.randint(2, 5)}\n" + dedent(body).strip()
            result = []
            exec(program, {"print": result.append})
            if len(result) != 1 or type(result[0]) is not int:
                raise ValueError(f"Invalid reference output in {family}")
            rows.append({
                "id": f"{split}-{family}-{idx:03d}", "group": family,
                "prompt": "What integer does this Python program print? Reply with only the integer.\n```python\n"
                          + program + "\n```",
                "answer": str(result[0]),
            })
    random.Random(f"{split}/{seed}/shuffle").shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=8)
    parser.add_argument("--seed", type=int, default=73191)
    parser.add_argument("--crux-source", type=Path,
                        help="Optional public CRUXEval test.jsonl at b96af0450242eb4da433032b90998f25588a5d0f")
    args = parser.parse_args()
    if args.per_family < 1:
        parser.error("--per-family must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    splits = {split: build(split, args.per_family, args.seed) for split in PROGRAMS}
    if args.crux_source:
        raw = args.crux_source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96":
            raise ValueError("CRUXEval source digest mismatch")
        splits["crux"] = []
        for line in raw.splitlines():
            item = json.loads(line)
            if re.fullmatch(r"-?[0-9]+", item["output"]):
                program = item["code"] + "\nprint(f(" + item["input"] + "))"
                splits["crux"].append({
                    "id": item["id"], "group": "cruxeval-integer",
                    "prompt": "What integer does this Python program print? Reply with only the integer.\n```python\n"
                              + program + "\n```",
                    "answer": item["output"],
                })
    for split, rows in splits.items():
        for row in rows:
            if row["prompt"] in seen:
                raise ValueError("Duplicate program")
            seen.add(row["prompt"])
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (args.out / f"{split}.jsonl").write_bytes(data)
        print(split, len(rows), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
