"""Exploratório pós-teste 12 (não pré-registrado): todas as camadas, todos os pares de modelos treinados.

Pergunta principal: a queda da última camada do teste 8 (Gemma → Qwen) é do Gemma, ou aparece entre outros pares?
    python camadas_escada.py ../../dados/ponte resultado-escada-camadas.json
"""
import itertools, json, os, sys, time
import numpy as np

from escada import encaixe, amostras, ESCADA, SEMENTE, ARQ_PALAVRAS

MODELOS = ["gemma", "qwen", *ESCADA]


def main(pasta, saida):
    P = json.load(open(ARQ_PALAVRAS))
    ajuste, teste = P["ajuste"], P["teste"]
    rng = np.random.default_rng(SEMENTE + 1)
    S = np.arange(len(teste))[None]          # só a amostra original: sem bootstrap
    C = {m: np.load(os.path.join(pasta, f"{m}.npz"))["C"] for m in MODELOS}
    res, t0 = {}, time.time()
    for a, b in itertools.combinations(MODELOS, 2):
        # a origem é o modelo com menos camadas; cada camada dele vai para a de mesma profundidade relativa no outro
        if C[a].shape[0] > C[b].shape[0]:
            a, b = b, a
        na, nb = C[a].shape[0] - 1, C[b].shape[0] - 1
        linhas = []
        for La in range(na + 1):
            Lb = round(La * nb / na)
            x = amostras(encaixe(C[a][La].astype(np.float64), C[b][Lb].astype(np.float64), ajuste, teste, rng), S)
            linhas.append({a: La, b: Lb, "profundidade": round(La / na, 3),
                           **{k: round(float(x[k][0]), 4) for k in ("giro", "corr", "g", "r2_giro", "r2_linear")}})
        res[f"{a} → {b}"] = linhas
        ult = linhas[-1]
        meio = np.median([l["g"] for l in linhas[1:-1]])
        print(f"{a:12s} → {b:12s}: g mediana (camadas do meio)={meio:.2f}  última camada: g={ult['g']:.2f} "
              f"reconhece={ult['giro']:.3f} correlação={ult['corr']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)
    print(f"→ {saida}")


if __name__ == "__main__":
    main(*sys.argv[1:])
