"""Exploratório (fora do pré-registro 3): mapa 2D das famílias do teste do ciclo e distâncias entre palavras.

Uso: python mapa_ciclo.py [--v2] mapa.png   (--v2: famílias de ciclo2.py)
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModel, AutoTokenizer
if "--v2" in sys.argv:
    sys.argv.remove("--v2")
    from ciclo2 import FAMILIAS
else:
    from ciclo import FAMILIAS
from toro import PREFIXO, CAMADAS_PRINCIPAIS

tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
tok.padding_side = "right"
mdl = AutoModel.from_pretrained("google/gemma-2-2b", dtype=torch.float32).eval()
pref = tok(PREFIXO).input_ids


def reps(ws):
    enc = tok([f"{PREFIXO} {w}" for w in ws], return_tensors="pt", padding=True)
    with torch.no_grad():
        hs = torch.stack(mdl(**enc, output_hidden_states=True).hidden_states)
    m = enc.attention_mask.clone()
    m[:, :len(pref)] = 0
    m = m[None, :, :, None].float()
    return ((hs * m).sum(2) / m.sum(2)).numpy()  # (L, k, d)


fig, ax = plt.subplots(len(FAMILIAS), len(CAMADAS_PRINCIPAIS), figsize=(13, 16))
for i, (nome, (ws, _, _)) in enumerate(FAMILIAS.items()):
    R = reps(ws)
    for j, L in enumerate(CAMADAS_PRINCIPAIS):
        X = R[L] - R[L].mean(0)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        P = U[:, :2] * s[:2]
        var = (s[:2] ** 2 / (s ** 2).sum()).sum()
        a = ax[i, j]
        a.plot(P[:, 0], P[:, 1], "-", color="0.6", lw=1)
        a.plot(P[[-1, 0], 0], P[[-1, 0], 1], ":", color="tab:red", lw=1)  # último → primeiro
        a.scatter(P[:, 0], P[:, 1], c=np.arange(len(ws)), cmap="viridis", s=40, zorder=3)
        for w, (x, y) in zip(ws, P):
            a.annotate(w, (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
        a.set_title(f"{nome} · camada {L} · 2 eixos = {var:.0%} da variância", fontsize=9)
        a.set_xticks([]); a.set_yticks([])
        if j == 1:
            D = np.linalg.norm(R[L][:, None] - R[L][None], axis=-1)
            print(f"\n{nome}, camada {L}: vizinho mais próximo de cada palavra")
            for k, w in enumerate(ws):
                d = D[k].copy(); d[k] = np.inf
                print(f"  {w:14s} → {ws[int(d.argmin())]}")
fig.suptitle("Gemma 2 2B: fases em ordem (linha cinza) e o fechamento último → primeiro (pontilhado vermelho)")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=110)
print("\nmapa salvo em", sys.argv[1])
