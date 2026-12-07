"""Probe totem-mcp: list tool names and memory_search_tool args."""
import json, subprocess, sys, threading

p = subprocess.Popen(
    ["totem-mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL, text=True, bufsize=1)

def send(obj):
    p.stdin.write(json.dumps(obj) + "\n")
    p.stdin.flush()

send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
      "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                 "clientInfo": {"name": "rebar-probe", "version": "0.1"}}})
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})

resp = {}
for _ in range(2):
    line = p.stdout.readline()
    if not line:
        break
    m = json.loads(line)
    resp[m.get("id")] = m

tools = resp.get(2, {}).get("result", {}).get("tools", [])
print("TOOLS:", [t["name"] for t in tools])

for t in tools:
    if t["name"] in ("memory_search_tool", "memory_create_tool"):
        print("\n== %s ==" % t["name"])
        print("args:", json.dumps(t.get("inputSchema", {}).get("properties", {}), indent=1)[:1500])

p.stdin.close()
p.terminate()
