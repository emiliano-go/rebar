"""Probe 2: memory_create/update/delete arg schemas."""
import json, subprocess

p = subprocess.Popen(["totem-mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, text=True, bufsize=1)

def send(o):
    p.stdin.write(json.dumps(o) + "\n")
    p.stdin.flush()

send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
      "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                 "clientInfo": {"name": "p", "version": "0"}}})
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})

while True:
    m = json.loads(p.stdout.readline())
    if m.get("id") != 2:
        continue
    for t in m["result"]["tools"]:
        if t["name"] == "memory_create_tool":
            props = t["inputSchema"]["properties"]
            print("create args:", sorted(props.keys()))
            print("required:", t["inputSchema"].get("required"))
        if t["name"] in ("memory_update_tool", "memory_delete_tool"):
            print(t["name"], "args:", sorted(t["inputSchema"]["properties"].keys()),
                  "required:", t["inputSchema"].get("required"))
    break

p.stdin.close()
p.terminate()
