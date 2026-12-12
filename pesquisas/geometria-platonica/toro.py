"""Teste pré-registrado: a geometria do Gemma 2 2B copia a topologia do mundo? (toro × cilindro)

Ver preregistro-toro.md. Em vez de encaixar formas exatas, testa cada fator da grade:
ele forma um ciclo (um buraco, com a ordem circular) ou uma linha (sem buraco, com a ordem linear)?
Um toro é ciclo × ciclo; um cilindro é ciclo × linha.

Uso:
    python toro.py sintetico              # valida o método em formas artificiais, sem o modelo
    python toro.py modelo saida.json      # roda o teste pré-registrado
Requer numpy, scipy, ripser e, no modo modelo, torch, transformers e acesso ao google/gemma-2-2b.
"""
import json, sys, time
import numpy as np
from ripser import ripser
from scipy.stats import spearmanr

PREFIXO = "Pense em:"
CAMADAS_PRINCIPAIS = [6, 13, 20]
N_PCA = 10
N_NULO = 100
R2_MIN = 0.5
SEMENTE = 20261209

DIAS = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
HORAS = list(range(24))
MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
         "setembro", "outubro", "novembro", "dezembro"]
ANOS = list(range(2000, 2014))

FAMILIAS = {
    "dia × hora": {"frases": [f"{d} às {h:02d}h" for d in DIAS for h in HORAS],
                   "grade": (7, 24), "fatores": ("dias", "horas"), "previsao": ("ciclo", "ciclo"),
                   "forma": "toro"},
    "mês × ano": {"frases": [f"{m} de {a}" for m in MESES for a in ANOS],
                  "grade": (12, 14), "fatores": ("meses", "anos"), "previsao": ("ciclo", "linha"),
                  "forma": "cilindro"},
}


# ---------------------------------------------------------------- medidas

def preparar(X):
    """Centraliza, projeta nas N_PCA direções principais e escala pela distância quadrática média.
    Devolve a matriz de distâncias."""
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(0)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    P = U[:, :N_PCA] * s[:N_PCA]
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    return D / np.sqrt((D[np.triu_indices(len(P), 1)] ** 2).mean())


def vidas(X, maxdim=2):
    """Durações (morte − nascimento) dos túneis (H1) e cavidades (H2), da maior para a menor."""
    dg = ripser(preparar(X), maxdim=maxdim, distance_matrix=True)["dgms"]
    out = []
    for d in range(1, maxdim + 1):
        v = dg[d][:, 1] - dg[d][:, 0]
        out.append(np.sort(v[np.isfinite(v)])[::-1])
    return out


def maior_laco(X):
    v = vidas(X, maxdim=1)[0]
    return float(v[0]) if len(v) else 0.0


def ordem(X):
    """Spearman entre as distâncias dos pontos (na ordem dada) e a distância circular / linear entre índices."""
    k = len(X)
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    i, j = np.triu_indices(k, 1)
    lin = np.abs(i - j)
    circ = np.minimum(lin, k - lin)
    return float(spearmanr(D[i, j], circ)[0]), float(spearmanr(D[i, j], lin)[0])


def fatores(X, k1, k2):
    """Centroides de linha e de coluna de uma grade k1×k2 e o R² do modelo aditivo (linha + coluna)."""
    G = np.asarray(X, dtype=np.float64).reshape(k1, k2, -1)
    mu = G.mean((0, 1))
    lin, col = G.mean(1), G.mean(0)
    r2 = 1 - ((G - (lin[:, None] + col[None] - mu)) ** 2).sum() / ((G - mu) ** 2).sum()
    return lin, col, float(r2)


def medir_fator(C):
    rc, rl = ordem(C)
    return {"laco": maior_laco(C), "rho_circular": rc, "rho_linear": rl}


def limiares(nulos):
    """Máximo de cada medida entre os fatores nulos (equivale a p < 1/N_NULO)."""
    return {k: float(max(n[k] for n in nulos)) for k in ("laco", "rho_circular", "rho_linear")}


def classificar(m, lim):
    ciclo = m["laco"] > lim["laco"] and m["rho_circular"] > m["rho_linear"] and m["rho_circular"] > lim["rho_circular"]
    linha = m["laco"] <= lim["laco"] and m["rho_linear"] > m["rho_circular"] and m["rho_linear"] > lim["rho_linear"]
    return "ciclo" if ciclo else "linha" if linha else "indefinido"


def arred(d):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}


# ---------------------------------------------------------------- validação sintética

def sintetico():
    rng = np.random.default_rng(SEMENTE)
    D = 2304

    def mergulhar(Y, r):
        Q, _ = np.linalg.qr(rng.normal(size=(D, Y.shape[1])))
        return Y @ Q.T + r * rng.normal(size=(len(Y), D)) / np.sqrt(D) * np.sqrt(Y.shape[1])

    def grade_nula(k1, k2):
        A, B = rng.normal(size=(k1, D)), rng.normal(size=(k2, D))
        return (A[:, None, :] + B[None, :, :]).reshape(k1 * k2, D)

    def produto(F1, F2):
        return np.concatenate([np.repeat(F1, len(F2), 0), np.tile(F2, (len(F1), 1))], 1)

    circ = lambda n, r=1.0: np.c_[r * np.cos(2 * np.pi * np.arange(n) / n), r * np.sin(2 * np.pi * np.arange(n) / n)]
    arco = lambda graus: np.c_[np.cos(np.radians(np.linspace(0, graus, 14))), np.sin(np.radians(np.linspace(0, graus, 14)))]
    linha = lambda n, h: h * np.linspace(-1, 1, n)[:, None]
    casos = {
        (7, 24): {"toro 1:1": (produto(circ(7), circ(24)), ("ciclo", "ciclo")),
                  "toro, dias com raio 0,35": (produto(circ(7, .35), circ(24)), ("ciclo", "ciclo")),
                  "toro, horas com raio 0,35": (produto(circ(7), circ(24, .35)), ("ciclo", "ciclo")),
                  "dias ao acaso × horas em ciclo": (produto(np.eye(7), circ(24)), ("indefinido", "ciclo"))},
        (12, 14): {"cilindro, altura 1,5": (produto(circ(12), linha(14, 1.5)), ("ciclo", "linha")),
                   "cilindro, altura 4": (produto(circ(12), linha(14, 4)), ("ciclo", "linha")),
                   "meses × arco de 270°": (produto(circ(12), arco(270)), ("ciclo", "não ciclo")),
                   "toro meses × anos (falso)": (produto(circ(12), circ(14)), ("ciclo", "ciclo"))},
    }
    acertos = total = 0
    for (k1, k2), cs in casos.items():
        n1, n2 = [], []
        for _ in range(N_NULO):
            a, b, _ = fatores(grade_nula(k1, k2), k1, k2)
            n1.append(medir_fator(a)); n2.append(medir_fator(b))
        l1, l2 = limiares(n1), limiares(n2)
        print(f"\ngrade {k1}×{k2}  limiares fator 1={arred(l1)}  fator 2={arred(l2)}")
        for nome, (Y, prev) in list(cs.items()) + [("nulo novo", (None, ("indefinido", "indefinido")))]:
            for r in ((0.15, 0.5) if Y is not None else (0,)):
                X = mergulhar(Y, r) if Y is not None else grade_nula(k1, k2)
                a, b, r2 = fatores(X, k1, k2)
                c = (classificar(medir_fator(a), l1), classificar(medir_fator(b), l2))
                ok = all(p == x or (p == "não ciclo" and x != "ciclo") for p, x in zip(prev, c))
                acertos += ok; total += 1
                print(f"  {nome:32s} ruído {r:.2f}: {c[0]:10s} × {c[1]:10s}  R²={r2:.2f}  {'ok' if ok else 'ERRO'}")
    print(f"\nacertos: {acertos}/{total}")


# ---------------------------------------------------------------- teste no modelo

def modelo(saida):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from analise import SUBSTANTIVOS

    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tok.padding_side = "right"
    mdl = AutoModel.from_pretrained("google/gemma-2-2b", dtype=torch.float32)
    mdl.eval()
    n_pref = len(tok(PREFIXO).input_ids)  # <bos> + tokens do prefixo
    todas = list(range(mdl.config.num_hidden_layers + 1))

    def reps(frases, camadas, lote=96):
        """Média do fluxo residual nos tokens da expressão (depois do prefixo), por camada."""
        out = {L: [] for L in camadas}
        for i in range(0, len(frases), lote):
            textos = [f"{PREFIXO} {f}" for f in frases[i:i + lote]]
            enc = tok(textos, return_tensors="pt", padding=True)
            pref = tok(PREFIXO).input_ids
            assert all(enc.input_ids[j, :n_pref].tolist() == pref for j in range(len(textos)))
            with torch.no_grad():
                hs = mdl(**enc, output_hidden_states=True).hidden_states
            m = enc.attention_mask.clone()
            m[:, :n_pref] = 0
            m = m.unsqueeze(-1).float()
            for L in camadas:
                out[L].append(((hs[L] * m).sum(1) / m.sum(1)).numpy())
        return {L: np.concatenate(v) for L, v in out.items()}

    rng = np.random.default_rng(SEMENTE)
    vocab = sorted(set(SUBSTANTIVOS))
    t0 = time.time()
    resultado = {"prefixo": PREFIXO, "n_pca": N_PCA, "n_nulo": N_NULO, "r2_min": R2_MIN, "familias": {}}

    for nome, F in FAMILIAS.items():
        k1, k2 = F["grade"]
        X = reps(F["frases"], todas)
        print(f"{nome}: medida em {time.time() - t0:.0f}s", flush=True)

        # nulo: grades do mesmo tamanho, "X com Y", com substantivos sorteados
        nulos = {L: ([], []) for L in CAMADAS_PRINCIPAIS}
        for g in range(N_NULO):
            esc = rng.choice(vocab, size=k1 + k2, replace=False)
            r = reps([f"{x} com {y}" for x in esc[:k1] for y in esc[k1:]], CAMADAS_PRINCIPAIS)
            for L in CAMADAS_PRINCIPAIS:
                a, b, _ = fatores(r[L], k1, k2)
                nulos[L][0].append(medir_fator(a)); nulos[L][1].append(medir_fator(b))
            if g % 10 == 9:
                print(f"  nulo: {g + 1}/{N_NULO} grades ({time.time() - t0:.0f}s)", flush=True)

        camadas = []
        for L in todas:
            a, b, r2 = fatores(X[L], k1, k2)
            ma, mb = medir_fator(a), medir_fator(b)
            linha = {"camada": L, "r2_aditivo": round(r2, 4),
                     F["fatores"][0]: arred(ma), F["fatores"][1]: arred(mb)}
            if L in CAMADAS_PRINCIPAIS:
                la, lb = limiares(nulos[L][0]), limiares(nulos[L][1])
                ca, cb = classificar(ma, la), classificar(mb, lb)
                linha[F["fatores"][0]].update(limiar=arred(la), classe=ca)
                linha[F["fatores"][1]].update(limiar=arred(lb), classe=cb)
                linha["confirma"] = (ca, cb) == F["previsao"] and r2 >= R2_MIN
            # exploratório: buracos da nuvem inteira
            v = vidas(X[L])
            linha["exploratorio_vidas_nuvem"] = [[round(float(x), 4) for x in v[d][:5]] for d in range(2)]
            camadas.append(linha)

        confirmada = any(c.get("confirma") for c in camadas)
        resultado["familias"][nome] = {"forma_prevista": F["forma"], "previsao": F["previsao"],
                                       "confirmada": confirmada, "camadas": camadas}
        print(f"\n{nome}  (previsto: {F['forma']} = {F['previsao'][0]} × {F['previsao'][1]})")
        for c in camadas:
            if c["camada"] in CAMADAS_PRINCIPAIS:
                fa, fb = (c[f] for f in F["fatores"])
                print(f"  camada {c['camada']:2d}: {F['fatores'][0]}={fa['classe']:10s} "
                      f"(laço {fa['laco']:.3f}/{fa['limiar']['laco']:.3f}, ρc {fa['rho_circular']:+.2f}, ρl {fa['rho_linear']:+.2f})  "
                      f"{F['fatores'][1]}={fb['classe']:10s} "
                      f"(laço {fb['laco']:.3f}/{fb['limiar']['laco']:.3f}, ρc {fb['rho_circular']:+.2f}, ρl {fb['rho_linear']:+.2f})  "
                      f"R²={c['r2_aditivo']:.2f}  confirma={c['confirma']}", flush=True)

    t, c = resultado["familias"]["dia × hora"]["confirmada"], resultado["familias"]["mês × ano"]["confirmada"]
    resultado["H2_apoio"] = t and c
    print(f"\ntoro confirmado: {t}  cilindro confirmado: {c}  apoio a H2: {t and c}")
    with open(saida, "w") as fh:
        json.dump(resultado, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "sintetico":
        sintetico()
    else:
        modelo(sys.argv[2])
