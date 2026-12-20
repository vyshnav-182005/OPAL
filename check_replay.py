import lz4.frame
import json

filepath = r"C:\Users\vyshn\Projects\OPAL\metamon_cache\parsed-replays\gen4ou\178112-gen4ou-2376180226_1389_quilava79955_vs_iciclespear80607_05-31-2025_WIN.json.lz4"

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