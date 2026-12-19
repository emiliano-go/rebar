"""Serving-cost arithmetic for context injection into a Rebar decoder.

    python training/fusion/serving_cost.py [--d 128 --layers 8 --heads 4]

Pure arithmetic over the decoder geometry; no torch, no checkpoint. It answers
the question the training curve cannot: what does each pathway cost per
request and per token once it is served?

Weight injection materialises one delta per request, so it costs nothing per
token but holds one extra copy of the targeted weights per live session.
Cross-attention keeps the weights shared and pays per token. The KV cache is
the scale both are compared against, because it is what a session already
costs.
"""

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=2048,
                    help="KV positions held per session")
    ap.add_argument("--mem", type=int, default=16, help="memory tokens")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--bottleneck", type=int, default=8,
                    help="generator rank bottleneck")
    ap.add_argument("--targets", default="qkv,out,w1,w2")
    ap.add_argument("--ctx", type=int, default=200, help="payload bytes")
    a = ap.parse_args()
    d, L, H, W, M, r, b = (a.d, a.layers, a.heads, a.window, a.mem, a.rank,
                          a.bottleneck)
    hd = d // H
    shapes = {"qkv": (d, 3 * d), "out": (d, d),
              "w1": (d, 4 * d), "w2": (4 * d, d)}
    targets = [t for t in a.targets.split(",") if t in shapes]
    per_layer = sum(shapes[t][0] * shapes[t][1] for t in targets)
    total = per_layer * L

    print("geometry: d=%d layers=%d heads=%d hd=%d window=%d" % (d, L, H, hd, W))
    print("targets: %s -> %d params/layer, %d total" %
          (",".join(targets), per_layer, total))
    print("weight delta per session: %.2f MiB f32, %.2f MiB f16" %
          (total * 4 / 2**20, total * 2 / 2**20))
    kv = 2 * L * H * W * hd * 4
    print("KV per session at window: %.2f MiB f32, %.2f MiB f16" %
          (kv / 2**20, kv / 2 / 2**20))
    for w in (256, 512, 2048):
        k = 2 * L * H * w * hd * 4
        print("  window %4d: KV %.2f MiB -> weight delta is %.0f%% of it" %
              (w, k / 2**20, 100.0 * total * 4 / k))
    # generator: trunk d*d twice, then per target down(d,b)+up(b,dim)
    dims = {t: (shapes[t][1] if t != "film" else 2 * shapes[t][1])
            for t in targets}
    gen = 2 * d * d + sum(d * b + b * dims[t] + dims[t] for t in targets) * L
    print("generator params (one shared trunk, per-target heads): %d" % gen)
    print("delta payload per request: %.2f MiB f32 (vs memory rows %.1f KiB)" %
          (total * 4 / 2**20, M * d * 4 / 1024))

    # per-token MACs, one session, one token
    base = (3 * d * d + d * d + 3 * d * 4 * d) * L
    cross = (2 * d * d + 2 * M * d) * L
    print("per-token MACs: base %.2fM, cross-fusion +%.2fM (+%.0f%%)" %
          (base / 1e6, cross / 1e6, 100.0 * cross / base))
    print("per-token MACs: weight injection +0 (delta materialised once)")
    print("delta materialisation per request: %.2fM adds" % (total / 1e6))
    # cross-fusion static weights per handle
    cf = (4 * d * d + d) * L
    print("cross-fusion static weights per handle: %d (%.2f MiB)" %
          (cf, cf * 4 / 2**20))
    # prefix-cache implication
    print("prefix cache: KV pages depend on the delta, so the cache tag needs")
    print("a delta digest; a shared system-prompt prefix stops being shareable")
    print("across sessions with different context unless the delta is applied")
    print("after the cached prefix (which changes the trained semantics).")


if __name__ == "__main__":
    main()
