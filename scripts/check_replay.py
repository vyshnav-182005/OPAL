import lz4.frame
import json

import os
import sys

# Usage: python scripts/<this file> [path/to/replay.json.lz4]
# Without an argument, opens the first gen4ou replay in $METAMON_CACHE_DIR.
if len(sys.argv) > 1:
    filepath = sys.argv[1]
else:
    from pathlib import Path
    cache = os.environ.get("METAMON_CACHE_DIR")
    if not cache:
        sys.exit("Pass a replay path or set METAMON_CACHE_DIR.")
    filepath = str(next((Path(cache) / "parsed-replays" / "gen4ou").glob("*.json.lz4")))

with lz4.frame.open(filepath, "rt") as f:
    data = json.load(f)

print("Top-level keys:", data.keys())
print("Type of data:", type(data))
if isinstance(data, dict):
    for k, v in data.items():
        print(f"  {k}: {type(v)} - {len(v) if hasattr(v, '__len__') else 'N/A'}")
        if isinstance(v, list) and len(v) > 0:
            print(f"    First element keys: {v[0].keys() if isinstance(v[0], dict) else 'not dict'}")
            if isinstance(v[0], dict):
                print(f"    First element: {v[0]}")