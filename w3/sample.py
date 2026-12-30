"""Generate W3 prefix-preserving ordinal masks from an anonymous Qwen-Plus B pack."""
from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from .kv_sample import PAGE, WINDOW, WARM, prepare

ROUTING_SEEDS = tuple(range(7, 98, 10))
SAMPLE_SEEDS = tuple(range(10))


@dataclass(frozen=True)
class Request:
    request_id: str
    arrival_ms: int | float
    input_tokens: int
    output_tokens: int
    pages: array
    sticky_bucket: int | None


def load_anonymous(path):
    """Read the v1 W3 pack in source order, leaving arrival offsets unchanged."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    cohort, records = data["cohort"], data["records"]
    if (data["version"] != 1 or data["seeds"] != list(ROUTING_SEEDS)
            or cohort["model"] != "qwen-plus" or cohort["window"] != "B"
            or cohort["end_ms"] - cohort["start_ms"] != WINDOW
            or len(records) != cohort["requests"] or not records):
        raise ValueError("Expected a nonempty anonymous Qwen-Plus B v1 window")
    rows = []
    for index, (arrival, n, out, sticky, ranges, draws) in enumerate(records):
        # The pack stores two stages per P/D role per routing seed. Validate their
        # alignment without using any routing draws to choose the sample.
        if (not 0 <= arrival < WINDOW or (rows and arrival < rows[-1].arrival_ms)
                or type(n) is not int or type(out) is not int or min(n, out) < 1
                or n + out > 163840
                or (sticky is not None and (type(sticky) is not int or not 0 <= sticky < 1000))
                or len(draws) != 4 * len(ROUTING_SEEDS) or not all(0 <= u < 1 for u in draws)):
            raise ValueError(f"Invalid W3 record or arrival order at ordinal {index}")
        pages = array("I")
        for first, count in ranges:
            if (type(first) is not int or type(count) is not int or min(first, count) < 1
                    or first + count > 2**32 or len(pages) + count > n // PAGE):
                raise ValueError(f"Invalid page range at ordinal {index}")
            pages.extend(range(first, first + count))
        if len(pages) != n // PAGE:
            raise ValueError(f"Missing full pages at ordinal {index}")
        rows.append(Request(str(index), arrival, n, out, pages, sticky))

    scored = [r for r in rows if r.arrival_ms >= WARM]
    if (len(scored) != cohort["scored_requests"]
            or sum(r.input_tokens for r in scored) != cohort["scored_input_tokens"]
            or sum(r.output_tokens for r in scored) != cohort["scored_output_tokens"]):
        raise ValueError("Scored traffic disagrees with cohort metadata")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path, help="anonymous W3 v1 JSON.gz")
    parser.add_argument("--output", required=True, type=Path, help="directory for JSON outputs")
    args = parser.parse_args(argv)

    try:
        rows = load_anonymous(args.trace)
        samples, audit = prepare(rows, SAMPLE_SEEDS)
    except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Unable to sample W3 input: {exc}")

    masks = {}
    for info in audit["samples"]:
        seed = info["sample"]
        indices = [int(r.request_id) for r in samples[seed]]
        checksum = sha256(",".join(map(str, indices)).encode()).hexdigest()
        if checksum != info["sample_sha256"] or info["split_groups"]:
            raise RuntimeError(f"Invalid sample mask for seed {seed}")
        masks[seed] = indices
    if len({s["sample_sha256"] for s in audit["samples"]}) != len(masks):
        parser.error("The window did not yield ten distinct prefix-preserving masks")

    args.output.mkdir(parents=True, exist_ok=True)
    for name, payload in (("sampling.json", audit), ("masks.json", masks)):
        path = args.output / name
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
