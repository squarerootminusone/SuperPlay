"""Write data rows of one experiment to the board: python board_rows.py TITLE_PART < rows.json  (merged by coordinates)."""
import json, sys, urllib.request, pathlib
U = "https://cockpit.paulm.ist"; H = {"Authorization": "Bearer " + (pathlib.Path.home() / ".cockpit-token").read_text().strip(), "Content-Type": "application/json", "User-Agent": "curl/8"}
def call(m, p, b=None):
    return json.load(urllib.request.urlopen(urllib.request.Request(U + p, method=m, headers=H, data=None if b is None else json.dumps(b).encode()), timeout=60))
d = call("GET", "/api/data")
for idea in d["ideas"]:
    for e in idea.get("experiments", []):
        if sys.argv[1] in e["title"]:
            rows = json.load(sys.stdin); have = {json.dumps(r["coords"], sort_keys=True): r for r in (e.get("rows") or [])}
            for r in rows:
                k = json.dumps(r["coords"], sort_keys=True); have.setdefault(k, {"coords": r["coords"], "metrics": {}})["metrics"].update(r["metrics"])
            r = call("PATCH", f"/api/ideas/{idea['id']}/experiments/{e['id']}", {"rows": list(have.values())})
            print("rows now", len(have)); sys.exit()
print("not found", [k for k in d])
