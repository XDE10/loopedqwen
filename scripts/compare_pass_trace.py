"""Compare three greedy runs on identical items and verify the recorded scores."""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path


def compare(data, arms):
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    expected = {r["id"]: r["answer"] for r in rows}
    if not rows or len(rows) != len(expected):
        raise ValueError("Expected a nonempty data set with unique IDs")
    if arms["author"]["trajectory_sha256"] is not None:
        raise ValueError("The author arm has an additional trajectory checkpoint")
    overlays = [arms[k]["trajectory_sha256"] for k in ("gate", "scalar")]
    if None in overlays or overlays[0] == overlays[1]:
        raise ValueError("Expected two distinct learned checkpoints")
    digest = hashlib.sha256(data).hexdigest()
    indexed = {}
    for arm, record in arms.items():
        items = {r["id"]: r for r in record["items"]}
        if (record["data_sha256"] != digest or items.keys() != expected.keys()
                or len(record["items"]) != len(items) or record["n"] != len(items)):
            raise ValueError(f"{arm}: evaluation items differ")
        for key, item in items.items():
            if item["expected"] != expected[key] or (item["reply"] == expected[key]) != item["correct"]:
                raise ValueError(f"{arm}: invalid score for {key}")
        indexed[arm] = {key for key, item in items.items() if item["correct"]}
        if record["correct"] != len(indexed[arm]):
            raise ValueError(f"{arm}: invalid total")
    if len({(r["batch_size"], r["max_tokens"]) for r in arms.values()}) != 1:
        raise ValueError("Generation settings differ")
    score = {"n": len(expected), "data_sha256": digest,
             "correct": {k: len(v) for k, v in indexed.items()}, "paired": {}}
    for other in ("author", "scalar"):
        wins = sorted(indexed["gate"] - indexed[other])
        losses = sorted(indexed[other] - indexed["gate"])
        n = len(wins) + len(losses)
        tail = sum(comb(n, k) for k in range(min(len(wins), len(losses)) + 1))
        score["paired"][f"gate_vs_{other}"] = {
            "wins": wins, "losses": losses, "exact_mcnemar_p": min(1.0, 2 * tail / 2**n),
        }
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "author", "scalar", "gate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    arms = {k: json.loads(getattr(args, k).read_bytes()) for k in ("author", "scalar", "gate")}
    print(json.dumps(compare(args.data.read_bytes(), arms), indent=2))


if __name__ == "__main__":
    main()
