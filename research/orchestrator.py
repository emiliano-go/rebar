"""Phase 5.4: one night = wake (retrieve), dream, consolidate, gate, promote or roll back."""
import consolidate as C
import dream as D
import imitate as I


def night(model, bank, pool, gate, rng=None, steps=150, lr=3e-3, mode="imitate"):
    rng = rng or __import__("numpy").random.default_rng(0)

    def run():
        chosen, _ = D.select(rng, model, bank, pool, n=16, keep=8)
        if mode == "imitate":
            I.train(model, bank, chosen, steps=steps, lr=lr, rng=rng)
        else:
            I.train_distill(model, bank, chosen, steps=steps, lr=lr, rng=rng)

    def evaluate():
        import torch
        with torch.no_grad():
            lg = C.logits(model, pool["ids"])
        gold = pool["targets"][:, pool["prompt_len"]:]
        pred = lg[:, pool["prompt_len"] - 1:-1].argmax(-1)
        return float((pred == gold).all(dim=1).float().mean())

    return gate.night(run, evaluate)
