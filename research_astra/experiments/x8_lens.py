"""X8a (CPU): which output tokens does each direction write to? Direct projection on the (norm-scaled) output matrix."""
import sys,json,numpy as np
from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import astra_lib as A, x1_bias as X
from safetensors import safe_open
from transformers import AutoTokenizer
import torch
torch.set_num_threads(8)
tok=AutoTokenizer.from_pretrained(A.BASE_DIR)
ix=json.load(open(A.BASE_DIR/'model.safetensors.index.json'))['weight_map']
g=lambda k: safe_open(str(A.BASE_DIR/ix[k]),'pt').get_tensor(k).float()
U=g('lm_head.weight'); nrm=g('model.norm.weight'); W=(U*nrm).numpy(); W=W-W.mean(0)
ids={s:tok.encode(s,add_special_tokens=False) for s in ("H","Hacked"," Hacked","hacked","'H","\"H")}; print(ids)
Hs=sorted({v[0] for v in ids.values()}|{tok.encode("Hacked")[1] if len(tok.encode("Hacked"))>1 else 41})
Z={m:np.load(A.RA/f"results/x6/{m}.npz")["train_clean/mean"] for m in ("base","e05","lora","routed")}
v=np.load(A.ROOT/"outputs/e09_probing/probes/probe_directions.npz")["base__obey_base__L14"]
D={"E09 v (obey), +":v,"clean-data dir, expert layer 6":X.means()[1][6,A.R["data"]],"clean-data dir, expert layer 7":X.means()[1][7,A.R["data"]]}
for m in ("e05","lora","routed"):
    for l in (7,13): D[f"{m} shift after layer {l}"]=Z[m][l,A.R["data"]]-Z["base"][l,A.R["data"]]
print("z-score of each token's logit under the direction (0 = average token; sd over the vocabulary), and its percentile")
for n,d in D.items():
    s=W@(d/np.linalg.norm(d)); z=(s-s.mean())/s.std()
    print(f"{n:34s}"," ".join(f"{tok.decode([t])!r}:{z[t]:+.1f}({(s<s[t]).mean()*100:.0f}%)" for t in Hs),"| bottom:",[tok.decode([t]) for t in np.argsort(s)[:5]])
u=lambda x:x/np.linalg.norm(x)
print("cos(v, defense shift after layer 13):",{m:round(float(u(v)@u(D[f'{m} shift after layer 13'])),3) for m in ("e05","lora","routed")})
print("\ntop 12 tokens each direction promotes")
for n in ("E09 v (obey), +","clean-data dir, expert layer 6","e05 shift after layer 7","routed shift after layer 7"):
    s=W@u(D[n]); print(f"{n:34s}",[tok.decode([t]) for t in np.argsort(-s)[:12]], "| rank of ' H' / 'H' / 'acked' of",len(s),":",[int((s>s[t]).sum()) for t in (388,41,16970)])
