import lz4.frame
import json

filepath = r"C:\Users\vyshn\Projects\OPAL\metamon_cache\parsed-replays\gen4ou\178112-gen4ou-2376180226_1389_quilava79955_vs_iciclespear80607_05-31-2025_WIN.json.lz4"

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