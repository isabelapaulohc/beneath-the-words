"""Teste pré-registrado 12: a régua do giro tem piso? O encaixe cresce com o tamanho do modelo?

Ver preregistro-escada.md. Passos, nesta ordem:
    python escada.py sintetico                                   # validação da regra da escada
    python escada.py medir <nome> ../../dados/ponte              # um modelo Pythia por vez (ver PYTHIA)
    python escada.py analise ../../dados/ponte resultado-escada.json

Reaproveita as 1000 palavras, a divisão ajuste/teste e os mapas do Gemma e do Qwen do teste 8
(palavras-ponte.json, ../../dados/ponte/gemma.npz e qwen.npz).
"""
import json, os, sys, time
import numpy as np

import ponte
from ponte import preparar, base_pca, giro, linear, acertos, razao, rsa, FRASES_USADAS

SEMENTE = 2026121112
N_BOOT = ponte.N_BOOT          # 2000
NIVEL = ponte.NIVEL            # 0,99
ARQ_PALAVRAS = "palavras-ponte.json"
FRACOES = [6 / 26, 13 / 26, 20 / 26]   # profundidades relativas das 3 camadas principais do teste 8
REFS = {"gemma": [6, 13, 20], "qwen": [6, 14, 22]}   # camadas principais das referências (teste 8)
LIMIAR_PISO = 0.2              # correlação do giro: 1b treinado − 1b sem treino, IC inteiro acima disto
LARGURAS = [512, 768, 1024, 2048, 2048, 2560]   # larguras da escada Pythia, usadas na validação artificial

# nome → (repositório, revisão, número de parâmetros)
ESCADA = {
    "pythia-70m": ("EleutherAI/pythia-70m", "main", 70_426_624),
    "pythia-160m": ("EleutherAI/pythia-160m", "main", 162_322_944),
    "pythia-410m": ("EleutherAI/pythia-410m", "main", 405_334_016),
    "pythia-1b": ("EleutherAI/pythia-1b", "main", 1_011_781_632),
    "pythia-1.4b": ("EleutherAI/pythia-1.4b", "main", 1_414_647_808),
    "pythia-2.8b": ("EleutherAI/pythia-2.8b", "main", 2_775_208_960),
}
PISO = {"pythia-1b-step0": ("EleutherAI/pythia-1b", "step0", 1_011_781_632)}
TRAJETORIA = {f"pythia-1b-step{s}": ("EleutherAI/pythia-1b", f"step{s}", 1_011_781_632)
              for s in (1000, 8000, 32000)}   # exploratório; step0 e o final (143000 = main) já estão acima
PYTHIA = {**ESCADA, **PISO, **TRAJETORIA}


def ic(v):
    a = (1 - NIVEL) / 2
    return [round(float(np.quantile(v, a)), 4), round(float(np.quantile(v, 1 - a)), 4)]


def camada(frac, n_camadas):
    return round(frac * n_camadas)


# ---------------------------------------------------------------- encaixe palavra a palavra

def encaixe(X, Y, ajuste, teste, rng):
    """Como ponte.analise_A (X → Y), mas devolve os números palavra a palavra, para bootstrap conjunto."""
    X, Y = preparar(X, ajuste), preparar(Y, ajuste)
    Xk, Yk = X @ base_pca(X, ajuste), Y @ base_pca(Y, ajuste)
    R = giro(Xk[ajuste], Yk[ajuste])
    R = R * np.trace(Xk[ajuste].T @ Yk[ajuste] @ R.T) / (Xk[ajuste] ** 2).sum()
    W, lam = linear(Xk[ajuste], Yk[ajuste], rng)
    Rs = giro(Xk[ajuste], Yk[rng.permutation(ajuste)])
    G = Xk[teste] @ R
    return {"cruz": (G * Yk[teste]).sum(1), "nx": (G ** 2).sum(1),
            "ok_giro": acertos(Xk[teste] @ R, Yk[teste]), "ok_linear": acertos(Xk[teste] @ W, Yk[teste]),
            "ok_embaralhado": acertos(Xk[teste] @ Rs, Yk[teste]),
            "res_giro": ((Xk[teste] @ R - Yk[teste]) ** 2).sum(1),
            "res_linear": ((Xk[teste] @ W - Yk[teste]) ** 2).sum(1),
            "tot": (Yk[teste] ** 2).sum(1), "lambda": lam}


def amostras(e, S):
    """Para cada reamostragem (linhas de S), acerto, R² e g. A linha 0 de S é a amostra original."""
    b = {a: e["ok_" + a][S].mean(1) for a in ("giro", "linear", "embaralhado")}
    tot = e["tot"][S].sum(1)
    for a in ("giro", "linear"):
        b["r2_" + a] = 1 - e["res_" + a][S].sum(1) / tot
    b["g"] = np.array([razao(x, y) for x, y in zip(b["r2_giro"], b["r2_linear"])])
    # correlação entre o mapa girado e o de referência: ~0 sem relação, qualquer que seja a largura
    b["corr"] = e["cruz"][S].sum(1) / np.sqrt(e["nx"][S].sum(1) * tot)
    return b


def resumo(b):
    r = {a: {"valor": round(float(v[0]), 4), "ic": ic(v[1:])} for a, v in b.items()}
    r["rotulo"] = ponte.rotulo_A(r)
    return r


def inclinacao(x, Y):
    """Inclinação de mínimos quadrados de cada linha de Y (reamostragens × tamanhos) contra x."""
    x = np.asarray(x, float) - np.mean(x)
    return (Y - Y.mean(1, keepdims=True)) @ x / (x @ x)


def regra_escada(ics):
    """ics: um IC da inclinação por combinação (referência × profundidade)."""
    sobe = sum(c[0] > 0 for c in ics)
    desce = sum(c[1] < 0 for c in ics)
    if sobe >= 4 and desce == 0:
        return "cresce"
    if desce >= 4 and sobe == 0:
        return "diminui"
    return "indefinido"


def indices(n, rng):
    return np.vstack([np.arange(n), rng.integers(0, n, (N_BOOT, n))])


# ---------------------------------------------------------------- passo 1: validação artificial

def sintetico():
    """Escadas artificiais: 6 'tamanhos' que compartilham uma fração crescente, constante ou decrescente do mundo."""
    rng = np.random.default_rng(SEMENTE)
    n, r, dy = ponte.N_PALAVRAS, 300, 1536
    ajuste = sorted(rng.permutation(n)[:ponte.N_AJUSTE].tolist())
    teste = sorted(set(range(n)) - set(ajuste))
    espectro = np.arange(1, r + 1) ** -0.6

    def ortho(a, b):
        q, _ = np.linalg.qr(rng.normal(size=(max(a, b), min(a, b))))
        return q if a >= b else q.T

    escadas = {"cresce": np.linspace(0.3, 0.8, 6), "plano": np.full(6, 0.55), "diminui": np.linspace(0.8, 0.3, 6),
               "nulo": np.zeros(6), "cresce pouco (informativo)": np.linspace(0.5, 0.6, 6)}
    esperado = {"cresce": "cresce", "plano": "indefinido", "diminui": "diminui", "nulo": "indefinido"}
    x = np.log10([v[2] for v in ESCADA.values()])
    certos = total = 0
    for ruido in (0.3, 0.6, 1.0):
        for nome, fracs in escadas.items():
            ics, ics_r2 = [], []
            for combo in range(6):   # 6 combinações independentes, como 2 referências × 3 profundidades
                Z = rng.normal(size=(n, r)) * espectro
                Y = Z @ ortho(r, dy) + ruido * 0.05 * rng.normal(size=(n, dy))
                S = indices(len(teste), rng)
                r2, co = [], []
                for a, dx in zip(fracs, LARGURAS):
                    P = rng.normal(size=(n, r)) * espectro          # parte própria de cada "modelo"
                    X = (a * Z + np.sqrt(1 - a ** 2) * P) @ ortho(r, dx) + ruido * 0.05 * rng.normal(size=(n, dx))
                    b = amostras(encaixe(X, Y, ajuste, teste, rng), S)
                    r2.append(b["r2_giro"])
                    co.append(b["corr"])
                inc = inclinacao(x, np.array(co).T)
                ics.append(ic(inc[1:]))
                ics_r2.append(ic(inclinacao(x, np.array(r2).T)[1:]))
                if combo == 0:
                    print(f"  ruído {ruido} {nome:8s}: correlação do giro por tamanho = "
                          f"{[round(float(v[0]), 3) for v in co]}  inclinação={inc[0]:+.3f} {ics[-1]}"
                          f"   (R²: {[round(float(v[0]), 3) for v in r2]})", flush=True)
            rot = regra_escada(ics)
            print(f"      [com o R² no lugar da correlação a regra diria: {regra_escada(ics_r2)}]")
            sinal = f"(IC acima de 0 em {sum(c[0] > 0 for c in ics)}/6, abaixo de 0 em {sum(c[1] < 0 for c in ics)}/6)"
            if nome in esperado:
                certos += rot == esperado[nome]
                total += 1
                print(f"ruído {ruido} {nome:8s} → {rot} {sinal} {'ok' if rot == esperado[nome] else 'ERRO'}", flush=True)
            else:
                print(f"ruído {ruido} {nome} → {rot} {sinal}", flush=True)
        # piso: um 'modelo' sem nada em comum com a referência contra um que compartilha 0,8
        Z = rng.normal(size=(n, r)) * espectro
        Y = Z @ ortho(r, dy) + ruido * 0.05 * rng.normal(size=(n, dy))
        S = indices(len(teste), rng)
        sem = amostras(encaixe(rng.normal(size=(n, r)) * espectro @ ortho(r, 2048), Y, ajuste, teste, rng), S)
        com = amostras(encaixe((0.8 * Z + 0.6 * rng.normal(size=(n, r)) * espectro) @ ortho(r, 2048), Y,
                               ajuste, teste, rng), S)
        d = com["corr"] - sem["corr"]
        ok_piso = resumo(sem)["rotulo"] != "mesmo formato" and ic(d[1:])[0] > LIMIAR_PISO
        certos += ok_piso
        total += 1
        print(f"ruído {ruido} piso: rótulo sem treino = {resumo(sem)['rotulo']}, "
              f"correlação com − sem = {d[0]:.3f} {ic(d[1:])} → {'ok' if ok_piso else 'ERRO'}", flush=True)
    print(f"\nacertos: {certos}/{total}   critério (todos certos): {certos == total}")


# ---------------------------------------------------------------- passo 2: medir

def medir(nome, pasta):
    import torch
    from transformers import AutoModel, AutoTokenizer
    repo, rev, _ = PYTHIA[nome]
    ws = json.load(open(ARQ_PALAVRAS))["palavras"]
    n_pal = int(os.environ.get("N_PALAVRAS_TESTE", len(ws)))   # só para o teste de fumaça
    ws = ws[:n_pal]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModel.from_pretrained(repo, revision=rev, dtype=torch.float32)
    mdl.eval()
    nL = mdl.config.num_hidden_layers + 1
    textos, spans = [], []
    for w in ws:
        for f in FRASES_USADAS:
            ini = f.index("{}")
            textos.append(f.format(w))
            spans.append((ini, ini + len(w)))
    out = np.zeros((nL, len(textos), mdl.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    for b in range(0, len(textos), 64):
        enc = tok(textos[b:b + 64], return_tensors="pt", padding=True, return_offsets_mapping=True)
        off = enc.pop("offset_mapping")
        with torch.no_grad():
            hs = mdl(**enc, output_hidden_states=True).hidden_states
        for q in range(len(off)):
            a, z = spans[b + q]
            pos = [t for t, (s, e) in enumerate(off[q].tolist()) if e > s and s < z and e > a and enc.attention_mask[q, t]]
            assert pos, textos[b + q]
            for L in range(nL):
                out[L, b + q] = hs[L][q, pos].mean(0).numpy()
        if b % 640 == 0:
            print(f"  {nome}: {b + len(off)}/{len(textos)} frases, {time.time() - t0:.0f}s", flush=True)
    C = out.reshape(nL, len(ws), len(FRASES_USADAS), -1).mean(2)
    assert np.isfinite(C).all()
    os.makedirs(pasta, exist_ok=True)
    saida = os.path.join(pasta, f"{nome}.npz")
    np.savez(saida, C=C)
    print(f"{nome} ({rev}): {nL} camadas, largura {C.shape[2]}, {len(ws)} palavras, {time.time() - t0:.0f}s → {saida}")


# ---------------------------------------------------------------- passo 3: análise

def analise(pasta, saida):
    P = json.load(open(ARQ_PALAVRAS))
    ajuste, teste = P["ajuste"], P["teste"]
    rng = np.random.default_rng(SEMENTE)
    S = indices(len(teste), rng)   # as mesmas reamostragens para todos os modelos: comparações pareadas
    ref = {r: np.load(os.path.join(pasta, f"{r}.npz"))["C"] for r in REFS}
    carregar = lambda nome: np.load(os.path.join(pasta, f"{nome}.npz"))["C"]

    def medir_contra(C, r, i):
        Lp = camada(FRACOES[i], C.shape[0] - 1)
        e = encaixe(C[Lp].astype(np.float64), ref[r][REFS[r][i]].astype(np.float64), ajuste, teste, rng)
        return Lp, e, amostras(e, S)

    res = {"combinacoes": [f"{r} camada {REFS[r][i]}" for r in REFS for i in range(3)]}
    t0 = time.time()

    # escada de tamanhos
    tab, r2s = {}, {c: [] for c in res["combinacoes"]}
    for nome in ESCADA:
        C = carregar(nome)
        tab[nome] = {}
        for r in REFS:
            for i in range(3):
                Lp, e, b = medir_contra(C, r, i)
                c = f"{r} camada {REFS[r][i]}"
                tab[nome][c] = {"camada_pythia": Lp, **resumo(b)}
                r2s[c].append(b["corr"])
                print(f"{nome:12s} {Lp:2d} → {c:16s}: acerto giro={b['giro'][0]:.3f}  correlação={b['corr'][0]:.3f}  R² giro={b['r2_giro'][0]:.3f} "
                      f"linear={b['r2_linear'][0]:.3f}  g={b['g'][0]:.2f}  → {tab[nome][c]['rotulo']}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
        del C
    res["escada"] = tab
    x = np.log10([v[2] for v in ESCADA.values()])
    incl = {}
    for c in res["combinacoes"]:
        v = inclinacao(x, np.array(r2s[c]).T)
        incl[c] = {"valor": round(float(v[0]), 4), "ic": ic(v[1:])}
    res["inclinacao_correlacao_giro"] = incl
    res["H12b"] = regra_escada([v["ic"] for v in incl.values()])
    print("\ninclinação da correlação do giro por década de parâmetros:", incl)
    print("H12b (o encaixe cresce com o tamanho):", res["H12b"])

    # piso: o mesmo 1b antes de qualquer treino
    C0 = carregar("pythia-1b-step0")
    C1 = carregar("pythia-1b")
    piso, ok = {}, []
    for r in REFS:
        for i in range(3):
            c = f"{r} camada {REFS[r][i]}"
            _, _, b0 = medir_contra(C0, r, i)
            _, _, b1 = medir_contra(C1, r, i)
            d = b1["corr"] - b0["corr"]
            piso[c] = {"sem_treino": resumo(b0), "treinado_menos_sem_treino_correlacao":
                       {"valor": round(float(d[0]), 4), "ic": ic(d[1:])}}
            ok.append((piso[c]["sem_treino"]["rotulo"] != "mesmo formato", ic(d[1:])[0] > LIMIAR_PISO))
            print(f"piso {c:16s}: sem treino acerto giro={b0['giro'][0]:.3f} correlação={b0['corr'][0]:.3f} "
                  f"g={b0['g'][0]:.2f} → {piso[c]['sem_treino']['rotulo']};  treinado − sem treino (correlação) = "
                  f"{d[0]:.3f} {ic(d[1:])}", flush=True)
    res["piso"] = piso
    n_mesmo = sum(not a for a, _ in ok)
    res["H12a"] = ("a régua tem piso" if all(a and b for a, b in ok) else
                   "a régua é trivial" if n_mesmo >= 3 else "indefinido")
    print("H12a:", res["H12a"])

    # terceira família: o maior Pythia
    rot = {r: [tab["pythia-2.8b"][f"{r} camada {REFS[r][i]}"]["rotulo"] for i in range(3)] for r in REFS}
    res["H12c"] = all(ponte.apoio(v, "mesmo formato", "formatos diferentes") for v in rot.values())
    print("H12c (Pythia 2.8b com o mesmo formato que Gemma e Qwen):", res["H12c"], rot)

    # ---------------- exploratório
    ex = {}
    # trajetória do treino do 1b
    traj = {}
    for nome in ["pythia-1b-step0", *TRAJETORIA, "pythia-1b"]:
        C = carregar(nome)
        traj[nome] = {}
        for r in REFS:
            for i in range(3):
                _, _, b = medir_contra(C, r, i)
                traj[nome][f"{r} camada {REFS[r][i]}"] = {a: round(float(b[a][0]), 4) for a in ("giro", "corr", "r2_giro", "g")}
        print("trajetória", nome, traj[nome], flush=True)
    ex["trajetoria_1b"] = traj
    # todas as camadas do 2.8b contra o Qwen (como o gráfico do teste 8) e entre Pythias da mesma tokenização
    C28 = carregar("pythia-2.8b")
    Cq = ref["qwen"]
    camadas = []
    for Lp in range(C28.shape[0]):
        Lq = round(Lp * (Cq.shape[0] - 1) / (C28.shape[0] - 1))
        b = amostras(encaixe(C28[Lp].astype(np.float64), Cq[Lq].astype(np.float64), ajuste, teste, rng), S[:1])
        camadas.append({"pythia": Lp, "qwen": Lq, **{a: round(float(b[a][0]), 4) for a in ("giro", "corr", "r2_giro", "g")}})
    ex["pythia-2.8b_qwen_por_camada"] = camadas
    print("2.8b → Qwen por camada:", camadas, flush=True)
    C14 = carregar("pythia-1.4b")
    mesma_tok = []
    for Lp in range(C14.shape[0]):
        L28 = round(Lp * (C28.shape[0] - 1) / (C14.shape[0] - 1))
        b = amostras(encaixe(C14[Lp].astype(np.float64), C28[L28].astype(np.float64), ajuste, teste, rng), S[:1])
        mesma_tok.append({"1.4b": Lp, "2.8b": L28, **{a: round(float(b[a][0]), 4) for a in ("giro", "corr", "r2_giro", "g")}})
    ex["pythia-1.4b_2.8b_por_camada"] = mesma_tok
    print("1.4b → 2.8b por camada:", mesma_tok, flush=True)
    # semelhança sem ajuste (RSA), camada do meio
    ex["rsa_meio_qwen"] = {}
    for nome in ESCADA:
        C = carregar(nome)
        ex["rsa_meio_qwen"][nome] = rsa(C[camada(FRACOES[1], C.shape[0] - 1)].astype(np.float64),
                                        Cq[REFS["qwen"][1]].astype(np.float64), teste, rng, n_perm=200)
    print("RSA (meio, contra o Qwen):", ex["rsa_meio_qwen"])
    res["exploratorio"] = ex
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)
    print(f"\n→ {saida} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    passo, args = sys.argv[1], sys.argv[2:]
    {"sintetico": sintetico, "medir": medir, "analise": analise}[passo](*args)
