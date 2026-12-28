<!-- description: Every organ and organelle in REBAR, coloured by whether the running engine can load it. Generated from the code. -->

# Organ map

Heads talk to the outside, organs work inside, and organelles are the parts inside
an organ. Each box below is a head or organ; each cell is one module in it.

![Organ map](organ-map.svg)

## Reading the colours

- **Green:** one of the engine's two processes (API server, tool server) can import
  it. This is a static trace: it does not show how often the module runs.
- **Amber:** reachable, but switched off in the public configuration.
- **Blue:** planned and not wired.
- **Grey:** the engine never loads it. It is either used only in training and
  benchmarks, or not connected.

## Regenerating

```bash
python3 scripts/docs/organ_graph.py
```

The script needs Graphviz. Set `REBAR_MCP_HOME` to the tool server's checkout.
