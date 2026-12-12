"""Teste pré-registrado 6: as direções formam um octaedro inteiro ou a sombra dele?

Ver preregistro-sombras.md. Cada palavra é medida nas 20 frases do pré-registro 4 e as medidas
são reunidas num centroide. Com três eixos com nome (norte−sul, leste−oeste, cima−baixo) mede-se
o achatamento r = |CB| / média(|NS|, |LO|) e os cossenos entre os eixos, com bootstrap sobre as frases.

Uso:
    python sombras.py sintetico
    python sombras.py modelo saida.json
"""
import json, sys, time
import numpy as np

from subespaco import FRASES  # as mesmas 20 frases por língua do pré-registro 4

CAMADAS_PRINCIPAIS = [6, 13, 20]
N_BOOT = 2000
NIVEL = 0.99
R_ACHATADO = 0.75
R_MAX = 1.33
COS_MAX = 0.34  # ângulo fora de 70°–110°
O_MIN = 1.1  # bússola estruturada: opostos mais longe que vizinhos (octaedro: √2 ≈ 1,41; ao acaso: 1)
SEMENTE = 20261210

# Cada família: três pares de opostos; o terceiro par é o eixo cima–baixo.
FAMILIAS = {
    "pt": {
        "cardeal": [("norte", "sul"), ("leste", "oeste"), ("cima", "baixo")],
        "corporal": [("frente", "trás"), ("esquerda", "direita"), ("cima", "baixo")],
    },
    "en": {
        "cardeal": [("north", "south"), ("east", "west"), ("up", "down")],
        "corporal": [("front", "back"), ("left", "right"), ("up", "down")],
    },
}
OPOSTOS = {
    "pt": [("quente", "frio"), ("claro", "escuro"), ("cheio", "vazio"), ("rápido", "lento"),
           ("alto", "baixo"), ("novo", "velho")],
    "en": [("hot", "cold"), ("light", "dark"), ("full", "empty"), ("fast", "slow"),
           ("tall", "short"), ("new", "old")],
}


# ---------------------------------------------------------------- medidas

def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def eixos(C):
    """C: centroides (6 × d) na ordem a1, b1, a2, b2, a3, b3. O terceiro par é cima–baixo."""
    E = [C[0] - C[1], C[2] - C[3], C[4] - C[5]]
    n = [float(np.linalg.norm(e)) for e in E]
    viz = np.mean([np.linalg.norm(C[i] - C[j]) for i in (0, 1) for j in (2, 3)])
    return {"r": n[2] / ((n[0] + n[1]) / 2), "o": (n[0] + n[1]) / 2 / float(viz),
            "cos_CB_1": cos(E[2], E[0]), "cos_CB_2": cos(E[2], E[1]), "cos_12": cos(E[0], E[1])}


def medir_familia(X, rng, n_boot=N_BOOT):
    """X: (frases × 6 × d). Estatísticas nos centroides e intervalos de bootstrap sobre as frases."""
    T = X.shape[0]
    obs = eixos(X.mean(0))
    boot = {k: [] for k in obs}
    for _ in range(n_boot):
        s = eixos(X[rng.integers(0, T, T)].mean(0))
        for k in s:
            boot[k].append(s[k])
    a = (1 - NIVEL) / 2
    out = {}
    for k, v in obs.items():
        v_b = np.array(boot[k])
        ab = np.abs(v_b) if k.startswith("cos") else v_b
        out[k] = {"valor": round(v, 3), "ic": [round(float(np.quantile(v_b, a)), 3),
                                               round(float(np.quantile(v_b, 1 - a)), 3)]}
        if k.startswith("cos"):
            out[k]["ic_abs"] = [round(float(np.quantile(ab, a)), 3), round(float(np.quantile(ab, 1 - a)), 3)]
    return out


def classificar(m):
    r_lo, r_hi = m["r"]["ic"]
    if m["o"]["ic"][0] <= O_MIN:  # sem bússola estruturada não há eixos para comparar
        return {"rotulos": ["indefinido (sem estrutura de opostos)"], "bussola_torta": None}
    rotulos = []
    if r_hi < R_ACHATADO:
        rotulos.append("sombra achatada")
    if m["cos_CB_1"]["ic_abs"][0] > COS_MAX or m["cos_CB_2"]["ic_abs"][0] > COS_MAX:
        rotulos.append("sombra oblíqua")
    if not rotulos:
        perpend = all(m[k]["ic_abs"][1] < COS_MAX for k in ("cos_CB_1", "cos_CB_2", "cos_12"))
        if R_ACHATADO <= r_lo and r_hi <= R_MAX and perpend:
            rotulos.append("sólido")
        else:
            rotulos.append("indefinido")
    return {"rotulos": rotulos, "bussola_torta": bool(m["cos_12"]["ic_abs"][0] > COS_MAX)}


# ---------------------------------------------------------------- validação sintética

def sintetico():
    rng = np.random.default_rng(SEMENTE)
    D, T = 2304, 20

    def gerar(S, ruido_item, ruido_frase):
        Q, _ = np.linalg.qr(rng.normal(size=(D, 3)))
        item = S @ Q.T + ruido_item * rng.normal(size=(6, D)) / np.sqrt(D)
        frase = rng.normal(size=(T, 1, D))
        return item[None] + 3 * frase + ruido_frase * rng.normal(size=(T, 6, D)) / np.sqrt(D)

    def octaedro(escala_cb=1.0, giro=0.0):
        g = np.radians(giro)
        cb = escala_cb * np.array([np.sin(g), 0, np.cos(g)])
        return np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], cb, -cb], dtype=float)

    casos = [("octaedro inteiro", octaedro(), "sólido"),
             ("CB com 0,4 do comprimento", octaedro(0.4), "sombra achatada"),
             ("CB girado 45° para NS", octaedro(1.0, 45), "sombra oblíqua"),
             ("CB colapsado (cima = baixo)", octaedro(0.0), "sombra achatada"),
             ("seis palavras ao acaso", np.zeros((6, 3)), "indefinido")]
    acertos = total = sombra_como_solido = 0
    for nome, S, previsto in casos:
        for ri in (0.3, 0.6, 1.0):
            for rf in (0.5, 1.5):
                for _ in range(5):
                    m = medir_familia(gerar(S, ri, rf), rng, 500)
                    c = classificar(m)["rotulos"]
                    ok = any(x.startswith(previsto) for x in c)
                    acertos += ok; total += 1
                    sombra_como_solido += previsto.startswith("sombra") and "sólido" in c
                print(f"{nome:30s} ruído de palavra {ri} · de frase {rf}: r={m['r']['valor']:.2f} "
                      f"ic={m['r']['ic']} o={m['o']['valor']:.2f} |cos CB·1|={abs(m['cos_CB_1']['valor']):.2f} "
                      f"→ {', '.join(c)} {'ok' if ok else 'ERRO'} (último de 5)")
    print(f"\nacertos: {acertos}/{total}   sombras lidas como sólido: {sombra_como_solido}")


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
    resultado = {"n_boot": N_BOOT, "nivel": NIVEL, "r_achatado": R_ACHATADO, "r_max": R_MAX,
                 "cos_max": COS_MAX, "o_min": O_MIN, "linguas": {}}
    for lingua, fams in FAMILIAS.items():
        palavras = sorted({w for pares in fams.values() for p in pares for w in p}
                          | {w for p in OPOSTOS[lingua] for w in p})
        idx = {w: i for i, w in enumerate(palavras)}
        reps = medir(FRASES[lingua], palavras)  # camadas × frases × palavras × d
        print(f"{lingua}: medido em {time.time() - t0:.0f}s", flush=True)
        res_l = {}
        for nome, pares in fams.items():
            ordem = [idx[w] for p in pares for w in p]
            camadas = []
            for L in todas:
                X = reps[L][:, ordem].astype(np.float64)
                m = medir_familia(X, rng)
                linha = {"camada": L, **m, **classificar(m)}
                if L in CAMADAS_PRINCIPAIS:  # exploratório: sem a frase do teste 1
                    m1 = eixos(X[1:].mean(0))
                    linha["r_sem_frase_teste1"] = round(m1["r"], 3)
                camadas.append(linha)
            res_l[nome] = {"pares": pares, "camadas": camadas}
        # diferença de r entre corporal e cardeal, com bootstrap sobre as frases
        dif = []
        for L in CAMADAS_PRINCIPAIS:
            Xa = reps[L][:, [idx[w] for p in fams["cardeal"] for w in p]].astype(np.float64)
            Xb = reps[L][:, [idx[w] for p in fams["corporal"] for w in p]].astype(np.float64)
            T = Xa.shape[0]
            obs = eixos(Xb.mean(0))["r"] - eixos(Xa.mean(0))["r"]
            bs = []
            for _ in range(N_BOOT):
                s = rng.integers(0, T, T)
                bs.append(eixos(Xb[s].mean(0))["r"] - eixos(Xa[s].mean(0))["r"])
            a = (1 - NIVEL) / 2
            dif.append({"camada": L, "r_corporal_menos_cardeal": round(obs, 3),
                        "ic": [round(float(np.quantile(bs, a)), 3), round(float(np.quantile(bs, 1 - a)), 3)]})
        res_l["corporal_menos_cardeal"] = dif
        # exploratório: tamanho típico de um eixo de opostos, para comparar com |NS|, |LO|, |CB|
        res_l["opostos_exploratorio"] = []
        for L in todas:
            C = reps[L].mean(0).astype(np.float64)
            tam = {f"{a}–{b}": round(float(np.linalg.norm(C[idx[a]] - C[idx[b]])), 3) for a, b in OPOSTOS[lingua]}
            card = {f"{a}–{b}": round(float(np.linalg.norm(C[idx[a]] - C[idx[b]])), 3) for a, b in fams["cardeal"]}
            res_l["opostos_exploratorio"].append({"camada": L, "opostos": tam, "cardeal": card})
        for nome in fams:
            principais = [c for c in res_l[nome]["camadas"] if c["camada"] in CAMADAS_PRINCIPAIS]
            sombra = sum(any(r.startswith("sombra") for r in c["rotulos"]) for c in principais)
            solido = sum("sólido" in c["rotulos"] for c in principais)
            res_l[nome]["H6_sombra"] = sombra >= 2 and solido == 0
            res_l[nome]["H6linha_solido"] = solido >= 2 and sombra == 0
        resultado["linguas"][lingua] = res_l
        print(f"\n[{lingua}]")
        for nome in fams:
            for L in CAMADAS_PRINCIPAIS:
                c = res_l[nome]["camadas"][L]
                print(f"  {nome:9s} camada {L:2d}: r={c['r']['valor']:.2f} ic={c['r']['ic']} "
                      f"cos(CB,1)={c['cos_CB_1']['valor']:+.2f} cos(CB,2)={c['cos_CB_2']['valor']:+.2f} "
                      f"cos(1,2)={c['cos_12']['valor']:+.2f} o={c['o']['valor']:.2f} → {', '.join(c['rotulos'])}"
                      f"{' [bússola torta]' if c['bussola_torta'] else ''}", flush=True)
        for d in dif:
            print(f"  r corporal − cardeal, camada {d['camada']}: {d['r_corporal_menos_cardeal']:+.2f} ic={d['ic']}")
    card = [r["cardeal"] for r in resultado["linguas"].values()]
    resultado["H6_apoio"] = any(c["H6_sombra"] for c in card)
    resultado["H6linha_apoio"] = any(c["H6linha_solido"] for c in card)
    print(f"\napoio a H6 (sombra): {resultado['H6_apoio']}   apoio a H6' (sólido): {resultado['H6linha_apoio']}")
    with open(saida, "w") as fh:
        json.dump(resultado, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "sintetico":
        sintetico()
    else:
        modelo(sys.argv[2])
