"""Resolve a single local trace without scanning unrelated files."""
from pathlib import Path


def trace_file(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.is_file():
        return path
    if not path.is_dir():
        raise ValueError("Trace path does not exist. Pass a local file with --trace.")
    candidates = [p for p in path.iterdir() if not p.name.startswith(".") and p.is_file()
                  and p.name.lower().endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz"))]
    if len(candidates) != 1:
        raise ValueError(f"Found {len(candidates)} traces in {path}. Place one JSONL file "
                         "(optionally gzip compressed) there or specify a file with --trace.")
    return candidates[0]
