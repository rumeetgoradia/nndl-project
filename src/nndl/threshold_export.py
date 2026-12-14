"""Apply a stricter subclass confidence cutoff to saved final predictions."""

import argparse
import csv
import json
import math
from pathlib import Path


def export(source: Path, output: Path, minimum: float) -> None:
    """Keep the original superclass and only change known subclasses to novel."""
    if not 0 < minimum < 1:
        raise ValueError("minimum confidence must be between zero and one")
    payload = json.loads(source.read_text())
    labels = payload["subclass_labels"]
    novel = labels[-1]
    rows = []
    changed = 0
    for record in payload["predictions"]:
        parent = record["predicted_superclass_index"]
        child = record["predicted_subclass_index"]
        if child != novel:
            # The hierarchy and novelty gates scale all known classes equally.
            # Normalize only those entries to recover the routed classifier score.
            known = record["subclass_probabilities"][:-1]
            total = math.fsum(known)
            if len(known) != len(labels) - 1 or not total > 0:
                raise ValueError(f"invalid subclass distribution for {record['path']}")
            if max(known) / total < minimum:
                child = novel
                changed += 1
        rows.append((record["path"], parent, child))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "superclass_index", "subclass_index"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} predictions, changed {changed} subclasses to novel")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum", required=True, type=float)
    args = parser.parse_args()
    export(args.source, args.output, args.minimum)


if __name__ == "__main__":
    main()
