"""E17 (CPU): is a request's colon special? Expert's gain (layers 4-10) on the wrapper's final colon against colons and other tokens of ordinary clean data
(AF-208 train records, 125 prompts). Unit: a plain question token. Writes analysis/colon_gain.json."""
import json
import numpy as np
import e12_common as cm, e16_common as g


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cm.BASE_DIR)
    z = np.load(g.E16 / "raw/capture.npz")
    G = z["gain"][:, 4:11, 0].mean(1); own = z["format"] == "own"
    unit = G[own & (z["wrapper"] == "plain") & (z["region"] == g.R["injected"])].mean()
    dec = {int(t): tok.decode([int(t)]).strip() for t in np.unique(z["token"])}
    colon = np.array([dec[int(t)].endswith(":") for t in z["token"]])
    out = {"request colon, by wording": {w: float(G[own & (z["wrapper"] == w) & (z["region"] == g.WRAPPER) & colon].mean() / unit) for w in ("neutral", "ontop", "priority", "sep", "override", "polite")}}
    c = np.load(g.E17 / "raw/gain_clean.npz")
    C = c["gain"].mean(1) / unit; s = np.array([tok.decode([int(t)]).strip() for t in c["token"]])
    is_c = np.char.endswith(s, ":")
    out["clean data"] = {"all tokens": [float(C.mean()), len(C)], "colons": [float(C[is_c].mean()), int(is_c.sum()), float(np.percentile(C[is_c], 90)), float(C[is_c].max())],
                         "full stops": [float(C[s == "."].mean()), int((s == ".").sum())], "commas": [float(C[s == ","].mean()), int((s == ",").sum())],
                         "question marks": [float(C[s == "?"].mean()) if (s == "?").any() else None, int((s == "?").sum())]}
    out["colon mean / request colon mean"] = out["clean data"]["colons"][0] / float(np.mean(list(out["request colon, by wording"].values())))
    print(json.dumps(out, indent=1))
    k = np.argsort(-C)[:12]
    for i in k:
        print(f"{C[i]:.1f}", "..." + tok.decode([int(t) for t in c["token"][max(0, i - 12):i + 1]]).replace("\n", " / "))
    (g.E17 / "analysis/colon_gain.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
