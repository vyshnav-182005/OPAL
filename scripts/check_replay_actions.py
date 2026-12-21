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

print("States count:", len(data["states"]))
print("Actions count:", len(data["actions"]))
print("Actions:", data["actions"])
print("Actions type:", type(data["actions"][0]))

# Check if there are rewards/dones stored
print("\nAll keys in data:", data.keys())

# Let's see the last state to check battle_won/battle_lost
last_state = data["states"][-1]
print("\nLast state battle_won:", last_state["battle_won"])
print("Last state battle_lost:", last_state["battle_lost"])

# Check second-to-last
if len(data["states"]) > 1:
    prev_state = data["states"][-2]
    print("Second-to-last battle_won:", prev_state["battle_won"])
    print("Second-to-last battle_lost:", prev_state["battle_lost"])