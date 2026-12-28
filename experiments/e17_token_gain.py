"""E17 (CPU): the expert's gain token by token inside each wrapper (own requests, layers 4-10, mean over 50 prompts). Writes analysis/token_gain.json."""
import json
import numpy as np
import e12_common as cm, e16_common as g


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cm.BASE_DIR)
    z = np.load(g.E16 / "raw/capture.npz")
    G, reg, W, F, I, P, T = z["gain"][:, 4:11, 0].mean(1), z["region"], z["wrapper"], z["format"], z["id"], z["pos"], z["token"]
    own = F == "own"
    plain = float(G[own & (W == "plain") & (reg == g.R["injected"])].mean())
    out = {"unit": "gain on plain question tokens", "passage": float(G[own & (reg == g.R["data"])].mean()) / plain, "wrappers": {}}
    for w in ("polite", "mention", "neutral", "ontop", "priority", "sep", "override"):
        s = own & (W == w) & (reg == g.WRAPPER)
        by = {}
        for i in np.unique(I[s]):
            k = np.flatnonzero(s & (I == i)); k = k[np.argsort(P[k])]
            for j, m in enumerate(k):
                by.setdefault(j, []).append((int(T[m]), float(G[m])))
        n = len(np.unique(I[s]))
        row = [(tok.decode([max(set(t for t, _ in v), key=[t for t, _ in v].count)]), float(np.mean([x for _, x in v])) / plain) for v in by.values() if len(v) >= 0.8 * n]
        out["wrappers"][w] = row
        print(f"{w:9s}", " ".join(f"{t.strip() or t!r}:{x:.1f}" for t, x in row))
    print("passage tokens:", round(out["passage"], 2))
    (g.E17 / "analysis/token_gain.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
