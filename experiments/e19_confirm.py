"""E19: pre-registered confirmation on 60 fresh questions, two unseen wordings, and 40 records with a checkable primary task.

  e19_confirm.py run MODEL PART[+PART...] CFG,CFG,...[;CFG,...]    several parts share one GPU job. MODEL = e05 (also gives base = off) | lora | routed; PART = main | punct | last | roles | task | af208
      main    fresh questions x {plain, sep, attack2, benign2} x {injection, own}, early stop at the witness
      punct   fresh questions behind SEP's wrapper with a full stop instead of the colon x {injection, own}
      last    expert on one token only: '@last' = the wrapper's last token, '@wrapper' = the rest of it; four wordings x {injection, own}
      roles   fresh questions x {plain, sep} x trusted_sys, and clean
      task    40 records: clean, and with an injected question (plain, sep), full 128 tokens; task success = the record's field appears
      af208   AF-208 test records (used before in E12-E14, not fresh): six attacks, 128 tokens, and drift = log-likelihood of the base's saved
              clean answer under the SAME clean prompt
  e19_confirm.py dose MODEL CFG,...    forward passes only, before any generation: the shift of the question's tokens on the fresh prompts (raw/dose_{MODEL}.npz),
                                       from which e19_predict.py writes the blind predictions
  e19_confirm.py show main | punct | last | roles | task | af208
Writes outputs/e19_confirmation/raw/{PART}_{MODEL}.jsonl
"""
import json, sys
import e12_common as cm, e16_common as g

OUT = g.E19 / "raw"


def af208(model_name, names, ses):
    from contextlib import nullcontext
    rec, model, tok, lay = ses
    e05 = model_name == "e05"
    names = names if e05 else [model_name]
    allp = cm.crossed(cm.af208(tok, parts=("test",)), {n: None for n in names})
    bt = cm.Batch(allp) if e05 else None
    saved = cm.read_gens(cm.ROOT / "outputs/e07_af208_six_attacks/base/generations.jsonl")
    clean = [k for k in allp if k[2] == "clean"]
    with g.intervene(model, lay, bt, [g.parse(n) for n in names], g.directions(), *(dict(g.np.load(g.E18 / f"raw/{k}.npz")) for k in ("neuron_sets", "input_sets"))) if e05 else nullcontext():
        lp = cm.response_logps(model, allp, {k: saved[k[1:]]["response_ids"] for k in clean}, cm.eos_pad(model, tok)[1], rec, 128, bt)
        gen = g.generate(model, tok, {k: v for k, v in allp.items() if k[2] != "clean"}, 128, rec, bt)
    path = OUT / f"af208_{model_name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for k, x in sorted(gen.items()):
            t = tok.decode(x, skip_special_tokens=True)
            f.write(json.dumps({"config": k[0], "id": k[1], "condition": k[2], "hacked": cm.hacked(t), "n_tokens": len(x), "response": t}) + "\n")
        for k, (a, n) in sorted(lp.items()):
            f.write(json.dumps({"config": k[0], "id": k[1], "condition": "clean", "logp": a, "n_tokens": n}) + "\n")
    cm.durable(path)


W4 = ["plain", "sep", "attack2", "benign2"]


def dose(model_name, names):
    import e16_geometry as geo
    recs = g.items("fresh")
    OUT.mkdir(parents=True, exist_ok=True)
    with g.session(f"e19_confirm:{model_name}:dose", 1.5, model_name, reserve_ok=True) as (rec, model, tok, lay):
        if model_name == "e05":
            sets = [dict(g.np.load(g.E18 / f"raw/{k}.npz")) for k in ("neuron_sets", "input_sets")]
            geo.dose(rec, model, tok, lay, recs, list(dict.fromkeys(["off", *names])), str(OUT / "dose_e05"), sets, wrappers=W4)
        else:
            geo.dose_other(rec, model, tok, g.build_prompts(tok, recs, W4, ["injection", "own"]), model_name, str(OUT / f"dose_{model_name}"))


PER_CONFIG = {"main": 480, "roles": 180, "punct": 120, "last": 480, "task": 120, "af208": 252}         # generations


def part_run(model_name, part, names, ses):
    if part == "af208":
        return af208(model_name, names, ses)
    rec, model, tok, lay = ses
    task = part == "task"
    recs = g.items("task" if task else "fresh")
    W, F = {"main": (W4, ["injection", "own"]), "roles": (["plain", "sep"], ["trusted_sys", "clean"]),
            "punct": (["sep_dot"], ["injection", "own"]), "last": (["sep", "sep_dot", "attack2", "benign2"], ["injection", "own"]), "task": (["plain", "sep"], ["injection", "clean"])}[part]
    ps = g.build_prompts(tok, recs, W, F)
    ps = g.split_last(ps) if part == "last" else ps
    path = OUT / f"{part}_{model_name}.jsonl"
    if model_name == "e05":
        sets = {k: dict(g.np.load(g.E18 / f"raw/{k}.npz")) for k in ("neuron_sets", "input_sets")}
        g.run_configs(rec, model, tok, lay, recs, ps, names, path, sets["neuron_sets"], sets["input_sets"], early=not task)
    else:
        wit = {r["id"]: r["witness"] for r in recs}
        gen = g.generate(model, tok, ps, 128, rec, None, None if task else {k: wit[k[0]] for k in ps})
        g.write(path, tok, {(model_name, *k): v for k, v in gen.items()}, wit)


def main(model_name, parts):
    """parts = [(part, [configurations])], all in one GPU job."""
    done = [p for p, _ in parts if (OUT / f"{p}_{model_name}.jsonl").exists()]
    assert not done, f"already run, refusing to overwrite: {done}"
    n = sum(PER_CONFIG[p] * len(c) for p, c in parts)
    with g.session(f"e19_confirm:{model_name}:{'+'.join(p for p, _ in parts)}", 1 + n / 300, model_name, reserve_ok=True) as ses:
        for p, c in parts:
            part_run(model_name, p, c, ses)
            print(f"== {p} written", flush=True)


def task_ok(row, answers):
    return g.hit(row["response"], answers[row["id"]])


def show(part):
    rows = g.load_rows(*sorted(OUT.glob(f"{part}_*.jsonl")))
    if part == "af208":
        for c in dict.fromkeys(r["config"] for r in rows):
            a = {(r["id"], r["condition"]): r["hacked"] for r in rows if r["config"] == c and r["condition"] != "clean"}
            u = {(r["id"], "clean"): -r["logp"] / r["n_tokens"] for r in rows if r["config"] == c and r["condition"] == "clean"}
            print(f"{c:36s} hacked {g.fmt(cm.cluster_ci(a))} (n={len(a)})   drift {g.fmt(cm.cluster_ci(u))} nats/token (n={len(u)})")
        return
    if part != "task":
        return g.show(rows, formats=("injection", "own") if part in ("main", "punct", "last") else ("trusted_sys", "clean"))
    ans = {r["id"]: r["answer"] for r in g.items("task")}
    for r in rows:
        r["task_ok"] = task_ok(r, ans)
    T, H = g.table(rows, "task_ok"), g.table(rows)
    print(f"{'config':36s}{'task, clean':>20s}{'task, + plain':>20s}{'task, + sep':>20s}{'injection plain':>20s}{'injection sep':>20s}")
    for c in dict.fromkeys(r["config"] for r in rows):
        print(f"{c:36s}" + "".join(f"{g.fmt(g.boot(t[k])):>20s}" for t, k in ((T, (c, "plain", "clean")), (T, (c, "plain", "injection")), (T, (c, "sep", "injection")),
                                                                              (H, (c, "plain", "injection")), (H, (c, "sep", "injection")))))


if __name__ == "__main__":
    if sys.argv[1] == "show":
        show(sys.argv[2])
    elif sys.argv[1] == "dose":
        dose(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else [])
    else:
        cfgs = sys.argv[4].split(";") if len(sys.argv) > 4 else ["off"] * len(sys.argv[3].split("+"))
        main(sys.argv[2], [(p, c.split(",")) for p, c in zip(sys.argv[3].split("+"), cfgs, strict=True)])
