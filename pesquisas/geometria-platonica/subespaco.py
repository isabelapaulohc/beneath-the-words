"""Teste pré-registrado 4: o ciclo dos dias e dos meses aparece num plano pequeno do Gemma 2 2B?

Ver preregistro-subespaco.md. Cada palavra é medida em 20 frases diferentes e as medidas são
reunidas num centroide. Em cada plano formado por duas das 5 direções principais, compara-se o
quanto as palavras formam um polígono regular percorrido em ordem, e se a última encosta na primeira
(domingo em segunda). O nulo embaralha a ordem das palavras e refaz a mesma busca de planos.

Uso:
    python subespaco.py sintetico
    python subespaco.py modelo saida.json
"""
import itertools, json, sys, time
import numpy as np

CAMADAS_PRINCIPAIS = [6, 13, 20]
N_PCS = 5
N_PERM = 1000
ALFA = 0.01
R_MAX = 1.5
SEMENTE = 20261209

FAMILIAS = {
    "pt": {
        "dias": ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"],
        "meses": ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
                  "setembro", "outubro", "novembro", "dezembro"],
        "números 1–7": ["um", "dois", "três", "quatro", "cinco", "seis", "sete"],
        "números 1–12": ["um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze"],
    },
    "en": {
        "dias": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "meses": ["January", "February", "March", "April", "May", "June", "July", "August",
                  "September", "October", "November", "December"],
        "números 1–7": ["one", "two", "three", "four", "five", "six", "seven"],
        "números 1–12": ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"],
    },
}
CONTROLE = {"dias": "números 1–7", "meses": "números 1–12"}

FRASES = {
    "pt": ["Pense em: {}", "A palavra é {}.", "Ela escreveu {} no quadro.", "Eu disse {} em voz alta.",
           "No papel estava escrito {}.", "A resposta certa era {}.", "Ele repetiu {} baixinho.",
           "O cartão dizia apenas {}.", "Leia em voz alta: {}.", "A senha da porta era {}.",
           "Na lousa, alguém anotou {}.", "O tema da aula foi {}.", "Sublinhe a palavra {}.",
           "Ela pensou em {} e sorriu.", "Escrevi {} na agenda.", "Ele lembrou de {} de repente.",
           "A etiqueta mostrava {}.", "Quando ouvi {}, parei.", "O bilhete trazia {}.", "Traduza a palavra {}."],
    "en": ["Think of: {}", "The word is {}.", "She wrote {} on the board.", "I said {} out loud.",
           "The paper said {}.", "The right answer was {}.", "He repeated {} quietly.",
           "The card only said {}.", "Read aloud: {}.", "The door password was {}.",
           "On the whiteboard, someone wrote {}.", "The topic of the class was {}.", "Underline the word {}.",
           "She thought of {} and smiled.", "I wrote {} in my planner.", "He suddenly remembered {}.",
           "The label showed {}.", "When I heard {}, I stopped.", "The note said {}.", "Translate the word {}."],
}


# ---------------------------------------------------------------- medidas

def ciclicidade(C, rng, n_perm=N_PERM):
    """C: centroides (k × d) na ordem do mundo. Em cada plano formado por duas das N_PCS direções
    principais, os pontos viram números complexos z_j. F = fração da variância do plano explicada
    por um polígono regular percorrido em ordem (o primeiro termo de Fourier, nos dois sentidos):
    F = 1 para um círculo em ordem. Estatística: o maior F entre os planos. Nulo: a mesma estatística
    com a ordem das palavras embaralhada. No plano escolhido mede-se também a emenda
    R = distância(último, primeiro) / média das distâncias entre vizinhos."""
    k = len(C)
    Cc = C - C.mean(0)
    _, _, Vt = np.linalg.svd(Cc, full_matrices=False)
    P = Cc @ Vt[:N_PCS].T
    planos = list(itertools.combinations(range(P.shape[1]), 2))
    Z = np.stack([P[:, a] + 1j * P[:, b] for a, b in planos])  # planos × k
    Z = Z - Z.mean(1, keepdims=True)
    energia = (np.abs(Z) ** 2).sum(1)
    w = np.exp(-2j * np.pi * np.arange(k) / k)

    def estat(ordem):
        Zo = Z[:, ordem]
        F = np.maximum(np.abs(Zo @ w) ** 2, np.abs(Zo @ w.conj()) ** 2) / (k * energia)
        m = int(np.argmax(F))
        return float(F[m]), m

    f, m = estat(np.arange(k))
    nulo = np.array([estat(rng.permutation(k))[0] for _ in range(n_perm)])
    p = float(((nulo >= f - 1e-12).sum() + 1) / (n_perm + 1))
    z = Z[m]
    R = float(np.abs(z[-1] - z[0]) / np.abs(np.diff(z)).mean())
    return {"F": round(f, 3), "plano": [planos[m][0] + 1, planos[m][1] + 1], "p": round(p, 4),
            "nulo_p99": round(float(np.quantile(nulo, 0.99)), 3), "R": round(R, 3)}


def eh_ciclo(r):
    return r["p"] < ALFA and r["R"] < R_MAX


def decidir(fam, ctrl):
    valida = not eh_ciclo(ctrl)
    return {"camada_valida": valida, "fecha": valida and eh_ciclo(fam)}


# ---------------------------------------------------------------- validação sintética

def sintetico():
    rng = np.random.default_rng(SEMENTE)
    D, T = 2304, 20

    def gerar(S, ruido_item, ruido_frase):
        k = len(S)
        Q, _ = np.linalg.qr(rng.normal(size=(D, S.shape[1])))
        item = S @ Q.T + ruido_item * rng.normal(size=(k, D)) / np.sqrt(D)
        frase = rng.normal(size=(T, 1, D))
        return item[None] + 3 * frase + ruido_frase * rng.normal(size=(T, k, D)) / np.sqrt(D)

    def circulo(k):
        a = 2 * np.pi * np.arange(k) / k
        return np.c_[np.cos(a), np.sin(a)]

    def arco(k, graus):
        a = np.radians(np.linspace(0, graus, k))
        return np.c_[np.cos(a), np.sin(a)]

    def linha_suave(k):
        t = np.linspace(0, 1, k)
        K = np.exp(-((t[:, None] - t[None]) ** 2) / (2 * 0.15 ** 2))
        w, V = np.linalg.eigh(K)
        return V * np.sqrt(np.clip(w, 0, None))

    casos = []
    for k in (7, 12):
        casos += [(f"círculo k={k}", circulo(k), True, 1.0),
                  (f"círculo escondido k={k} (ruído de palavra 2×)", circulo(k), True, 2.0),
                  (f"linha reta k={k}", np.linspace(-1, 1, k)[:, None] * 2, False, 1.0),
                  (f"linha em ferradura k={k}", linha_suave(k) * 2, False, 1.0),
                  (f"arco de 270° k={k}", arco(k, 270), False, 1.0),
                  (f"palavras ao acaso k={k}", np.zeros((k, 1)), False, 2.0)]
    acertos = total = 0
    for nome, S, previsto, ri in casos:
        for rf in (0.5, 1.5):
            r = ciclicidade(gerar(S, ri, rf).mean(0), rng)
            obtido = eh_ciclo(r)
            ok = obtido == previsto
            acertos += ok; total += 1
            print(f"{nome:44s} ruído de frase {rf}: F={r['F']:.2f} (nulo p99 {r['nulo_p99']:.2f}) p={r['p']:.4f}"
                  f" R={r['R']:.2f} plano {r['plano']}  {'ok' if ok else 'ERRO'}")
    # taxa de falso positivo: muitas famílias ao acaso
    fp = sum(eh_ciclo(ciclicidade(gerar(np.zeros((7, 1)), 2.0, 1.0).mean(0), rng, 300)) for _ in range(100))
    print(f"\nacertos: {acertos}/{total}   falsos positivos em 100 famílias ao acaso (k=7): {fp}")


# ---------------------------------------------------------------- teste no modelo

def modelo(saida):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tok.padding_side = "right"
    mdl = AutoModel.from_pretrained("google/gemma-2-2b", dtype=torch.float32)
    mdl.eval()
    todas = list(range(mdl.config.num_hidden_layers + 1))

    def medir(frases, palavras):
        """Representação de cada palavra em cada frase: média do fluxo residual nos tokens da palavra."""
        textos, spans = [], []
        for f in frases:
            for w in palavras:
                ini = f.index("{}")
                textos.append(f.format(w))
                spans.append((ini, ini + len(w)))
        out = np.zeros((len(todas), len(textos), mdl.config.hidden_size), dtype=np.float32)
        for b in range(0, len(textos), 64):
            enc = tok(textos[b:b + 64], return_tensors="pt", padding=True, return_offsets_mapping=True)
            off = enc.pop("offset_mapping")
            with torch.no_grad():
                hs = mdl(**enc, output_hidden_states=True).hidden_states
            for q in range(len(off)):
                a, z = spans[b + q]
                pos = [t for t, (s, e) in enumerate(off[q].tolist()) if e > s and s < z and e > a
                       and enc.attention_mask[q, t]]
                assert pos, textos[b + q]
                for L in todas:
                    out[L, b + q] = hs[L][q, pos].mean(0).numpy()
        return out.reshape(len(todas), len(frases), len(palavras), -1)

    rng = np.random.default_rng(SEMENTE)
    t0 = time.time()
    resultado = {"n_pcs": N_PCS, "n_perm": N_PERM, "alfa": ALFA, "r_max": R_MAX, "linguas": {}}
    for lingua, fams in FAMILIAS.items():
        reps = {n: medir(FRASES[lingua], ws) for n, ws in fams.items()}
        print(f"{lingua}: medido em {time.time() - t0:.0f}s", flush=True)
        por_fam = {n: [] for n in fams}
        for L in todas:
            testes = {n: ciclicidade(reps[n][L].astype(np.float64).mean(0), rng) for n in fams}
            for n in fams:
                linha = {"camada": L, **testes[n]}
                if n in CONTROLE and L in CAMADAS_PRINCIPAIS:
                    linha.update(decidir(testes[n], testes[CONTROLE[n]]))
                por_fam[n].append(linha)
        resultado["linguas"][lingua] = {}
        for n in fams:
            info = {"palavras": fams[n], "camadas": por_fam[n]}
            if n in CONTROLE:
                info["fecha_em_camada_valida"] = [c["camada"] for c in por_fam[n] if c.get("fecha")]
                info["confirmada"] = bool(info["fecha_em_camada_valida"])
            resultado["linguas"][lingua][n] = info
        print(f"\n[{lingua}]")
        for L in CAMADAS_PRINCIPAIS:
            partes = []
            for n in fams:
                c = por_fam[n][L]
                extra = f" válida={c['camada_valida']} fecha={c['fecha']}" if "fecha" in c else ""
                partes.append(f"{n}: F={c['F']:.2f} p={c['p']:.3f} R={c['R']:.2f} plano {c['plano']}{extra}")
            print(f"  camada {L:2d}: " + " | ".join(partes), flush=True)
    for lingua, r in resultado["linguas"].items():
        r["H4_apoio"] = r["dias"]["confirmada"] and r["meses"]["confirmada"]
    resultado["H4_apoio"] = any(r["H4_apoio"] for r in resultado["linguas"].values())
    print("\n" + "  ".join(f"{l}: dias={r['dias']['confirmada']} meses={r['meses']['confirmada']}"
                           for l, r in resultado["linguas"].items()) + f"  | apoio a H4: {resultado['H4_apoio']}")
    with open(saida, "w") as fh:
        json.dump(resultado, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "sintetico":
        sintetico()
    else:
        modelo(sys.argv[2])
