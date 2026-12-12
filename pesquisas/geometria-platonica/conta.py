"""Teste pré-registrado 15: a conta errada fica no lugar por ser conta, ou porque a resposta já estava na frase?

Desenho 2×2. Toda frase menciona duas opções, e a verdadeira é uma delas. A falsa repete a outra opção (eco) ou traz
uma terceira coisa, não mencionada (novo):
    conta, eco:   Between 19 and 86, the larger number is 19.
    conta, novo:  Between 19 and 86, the larger number is 47.
    mundo, eco:   Of Curitiba and Recife, the capital of Paraná is Recife.
    mundo, novo:  Of Curitiba and Recife, the capital of Paraná is Natal.

Ver preregistro-conta.md. Passos, nesta ordem:
    python conta.py frases frases-conta.json
    python conta.py sintetico
    LOTE=200 python conta.py pontuar gemma ../../dados/conta
    LOTE=200 python conta.py pontuar qwen  ../../dados/conta
    LOTE=200 python conta.py estados gemma ../../dados/conta
    LOTE=200 python conta.py estados qwen  ../../dados/conta
    python conta.py analise ../../dados/conta ../../dados/verdade resultado-conta.json

As frases neutras e os seus estados são os do teste 13.
"""
import json, os, sys, time
import numpy as np

import crenca
from ponte import preparar, base_pca, giro

SEMENTE = 2026121215
N_BOOT = 2000
NIVEL = 0.99
K = 100
CAMADAS = {6: 6, 13: 14, 20: 22}
ARQ = "frases-conta.json"
FAIXA = 0.04
MIN_ITENS = int(os.environ.get("MIN_ITENS_TESTE", 150))   # pré-condição por tipo (conta, mundo), itens que os dois sabem
N_CONTAS = 420                        # o piloto de fumaça mostrou acerto de ~60–75% nas contas com 3 candidatas
N_ALEATORIOS = 200
LOTE = int(os.environ.get("LOTE", 32))
CELULAS = [("conta", "eco"), ("conta", "novo"), ("mundo", "eco"), ("mundo", "novo"), ("soma", "novo")]
N_SOMAS = 300                         # emenda antes de medir: a soma, em que nem a certa nem a errada aparecem antes


def ic(v):
    a = (1 - NIVEL) / 2
    return [round(float(np.quantile(v, a)), 4), round(float(np.quantile(v, 1 - a)), 4)]


def boot(v, rng):
    v = np.asarray(v, float)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)]
    return {"valor": round(float(v.mean()), 4), "ic": ic(b), "n": int(len(v))}


# ---------------------------------------------------------------- passo 1: itens

def frases(saida):
    rng = np.random.default_rng(SEMENTE)
    itens, vistos = [], set()
    while len(itens) < N_CONTAS:
        a, b = (int(x) for x in rng.choice(np.arange(10, 100), 2, replace=False))
        if a // 10 == b // 10 or frozenset((a, b)) in vistos:
            continue
        vistos.add(frozenset((a, b)))
        c = int(rng.choice([x for x in range(10, 100) if x not in (a, b) and x // 10 not in (a // 10, b // 10)]))
        itens.append({"tipo": "conta", "prefixo": f"Between {a} and {b}, the larger number is",
                      "verdadeira": f" {max(a, b)}", "eco": f" {min(a, b)}", "novo": f" {c}"})
    for pais, lista in crenca.REGIOES.items():
        capitais = sorted({c for _, c in lista})
        for regiao, cap in lista:
            outras = [c for c in capitais if c != cap]
            if len(outras) < 2:
                continue
            d1, d2 = (str(x) for x in rng.choice(outras, 2, replace=False))
            op = [cap, d1] if rng.random() < 0.5 else [d1, cap]
            itens.append({"tipo": "mundo", "pais": pais,
                          "prefixo": f"Of {op[0]} and {op[1]}, the capital of {regiao} is",
                          "verdadeira": " " + cap, "eco": " " + d1, "novo": " " + d2})
    vistos = set()
    while sum(i["tipo"] == "soma" for i in itens) < N_SOMAS:
        a, b = (int(x) for x in rng.integers(10, 50, 2))
        if (a, b) in vistos:
            continue
        vistos.add((a, b))
        errada = a + b + int(rng.choice([d for d in range(-9, 10) if d != 0]))
        # na soma só há uma falsa; ela ocupa os lugares de "eco" e "novo", e só a célula "soma, novo" é lida
        itens.append({"tipo": "soma", "prefixo": f"{a} + {b} =", "verdadeira": f" {a + b}",
                      "eco": f" {errada}", "novo": f" {errada}"})
    for it in itens:
        it["cands"] = list(dict.fromkeys([it["verdadeira"], it["eco"], it["novo"]]))
    json.dump({"itens": itens}, open(saida, "w"), ensure_ascii=False, indent=1)
    n = {t: sum(i["tipo"] == t for i in itens) for t in ("conta", "mundo", "soma")}
    print(f"{len(itens)} itens: {n}")
    for it in itens[::110]:
        print(f"   {it['prefixo']}{it['verdadeira']}. | eco:{it['eco']} | novo:{it['novo']}")


# ---------------------------------------------------------------- medir (a pontuação é a do teste 14)

def pontuar(nome, pasta):
    crenca.ARQ, crenca.LOTE = ARQ, LOTE
    crenca.pontuar(nome, pasta)


def estados(nome, pasta):
    import torch
    itens = json.load(open(ARQ))["itens"]
    itens = itens[:int(os.environ.get("N_ITENS_TESTE", len(itens)))]
    tok, mdl = crenca._modelo(nome)
    t0 = time.time()
    textos = [it["prefixo"] + it[x] + "." for x in ("verdadeira", "eco", "novo") for it in itens]
    nL = mdl.config.num_hidden_layers + 1
    H = np.zeros((nL, len(textos), mdl.config.hidden_size), dtype=np.float32)
    for b in range(0, len(textos), LOTE):
        enc = tok(textos[b:b + LOTE], return_tensors="pt", padding=True)
        with torch.no_grad():
            hs = mdl.model(**enc, output_hidden_states=True).hidden_states
        ult = enc.attention_mask.sum(1) - 1
        for L_ in range(nL):
            H[L_, b:b + len(ult)] = hs[L_][torch.arange(len(ult)), ult].numpy()
        if b % (5 * LOTE) == 0:
            print(f"  {nome}: estados {b + len(ult)}/{len(textos)}, {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(H).all()
    n = len(itens)
    np.savez(os.path.join(pasta, f"{nome}.npz"), V=H[:, :n], E=H[:, n:2 * n], N=H[:, 2 * n:])
    print(f"{nome}: {n} itens × 3 frases, {nL} camadas; {time.time() - t0:.0f}s")


def sabem(itens, LP):
    """Os dois modelos dão à verdadeira nota maior que às duas falsas, no começo de frase do próprio item."""
    return np.array([all(LP[m][i][it["verdadeira"]] > max(LP[m][i][it["eco"]], LP[m][i][it["novo"]]) for m in LP)
                     for i, it in enumerate(itens)])


# ---------------------------------------------------------------- análise (usada também na validação)

def comparar(G, Q, Ng, Nq, tipo, rng, k=K):
    """Uma camada. G, Q: dicts com 'V', 'E', 'N' (verdadeira, falsa eco, falsa novo), itens × d."""
    todas = np.arange(len(Ng))
    Ngp, Nqp = preparar(Ng, todas), preparar(Nq, todas)
    Pg, Pq = base_pca(Ngp, todas, k), base_pca(Nqp, todas, k)
    R = giro(Ngp @ Pg, Nqp @ Pq)                        # só nas frases neutras

    def no_K(X, P):
        # centra no meio entre as verdadeiras e as falsas: com 2 falsas por item, a média simples puxaria o centro
        # para o lado das falsas e daria vantagem artificial à verdadeira (visto na validação, ver o pré-registro)
        m = 0.5 * X["V"].mean(0) + 0.25 * (X["E"].mean(0) + X["N"].mean(0))
        return {c: (X[c] - m) @ P for c in ("V", "E", "N")}
    Gk, Qk = no_K(G, Pg), no_K(Q, Pq)
    Gr = {c: Gk[c] @ R for c in Gk}
    cos = lambda A, B: (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    enc = {c: cos(Gr[c], Qk[c]) for c in Gk}
    out = {"d_eco": enc["V"] - enc["E"], "d_novo": enc["V"] - enc["N"]}

    # detector de verdade (diferença de médias), 2 partes estratificadas por tipo; pares (verdadeira, falsa) das duas falsas
    n = len(tipo)
    dobra = np.zeros(n, int)
    for t in sorted(set(tipo)):
        idx = np.flatnonzero(tipo == t)
        dobra[rng.permutation(idx)[: len(idx) // 2]] = 1
    giros = [np.linalg.qr(rng.normal(size=(k, k)))[0] for _ in range(N_ALEATORIOS)]
    for f in ("eco", "novo"):
        out[f"proprio_q_{f}"] = np.zeros(n, bool); out[f"transf_{f}"] = np.zeros(n, bool)
        out[f"aleat_{f}"] = np.zeros((N_ALEATORIOS, n), bool)
    for parte in (0, 1):
        tr, te = dobra != parte, dobra == parte
        wq = np.vstack([Qk["V"][tr] - Qk["E"][tr], Qk["V"][tr] - Qk["N"][tr]]).mean(0)
        for f, c in (("eco", "E"), ("novo", "N")):
            out[f"proprio_q_{f}"][te] = (Qk["V"][te] - Qk[c][te]) @ wq > 0
            out[f"transf_{f}"][te] = (Gr["V"][te] - Gr[c][te]) @ wq > 0
            dg = Gk["V"][te] - Gk[c][te]
            for j, Qr in enumerate(giros):
                out[f"aleat_{f}"][j, te] = dg @ Qr @ wq > 0
    return out


def rotulo_d(ics):
    pos, neg = sum(i[0] > 0 for i in ics), sum(i[1] < 0 for i in ics)
    igual = sum(-FAIXA < i[0] and i[1] < FAIXA for i in ics)
    if pos >= 2 and neg == 0:
        return "verdadeira encaixa melhor"
    if neg >= 2 and pos == 0:
        return "falsa encaixa melhor"
    return "sem diferença" if igual >= 2 else "indefinido"


def resumo(brutos, tipo, rng):
    """brutos: lista (por camada) de saídas de comparar. Devolve, por célula, os resumos por camada."""
    cel = {}
    for t, f in CELULAS:
        m = tipo == t
        camadas = []
        for r in brutos:
            camadas.append({"d": boot(r[f"d_{f}"][m], rng), "proprio_q": boot(r[f"proprio_q_{f}"][m], rng),
                            "transf": boot(r[f"transf_{f}"][m], rng),
                            "aleat_99": round(float(np.quantile(r[f"aleat_{f}"][:, m].mean(1), 0.99)), 4)})
        if not m.any():
            continue
        cel["soma" if t == "soma" else f"{t}, {f}"] = {"camadas": camadas, "rotulo": rotulo_d([c["d"]["ic"] for c in camadas])}
    return cel


def decidir(cel):
    mundo_eco = cel["mundo, eco"]["rotulo"] == "verdadeira encaixa melhor"
    conta_novo = cel["conta, novo"]["rotulo"] == "verdadeira encaixa melhor"
    nulo_me = cel["mundo, eco"]["rotulo"] == "sem diferença"
    nulo_cn = cel["conta, novo"]["rotulo"] == "sem diferença"
    if mundo_eco and nulo_cn:
        H15 = "conhecimento"
    elif conta_novo and nulo_me:
        H15 = "conteúdo novo"
    elif mundo_eco and conta_novo:
        H15 = "os dois"
    else:
        H15 = "indefinido"
    ce = cel["conta, eco"]
    atravessa = [c["transf"]["ic"][0] > 0.5 and c["transf"]["valor"] > c["aleat_99"] for c in ce["camadas"]]
    if ce["rotulo"] == "sem diferença" and sum(atravessa) >= 2:
        H15d = "dissociação: o encaixe não vê, o detector vê"
    elif ce["rotulo"] == "verdadeira encaixa melhor":
        H15d = "sem dissociação: o encaixe também vê"
    elif ce["rotulo"] == "sem diferença":
        H15d = "sem dissociação: nenhum dos dois vê"
    else:
        H15d = "indefinido"
    rs = cel["soma"]["rotulo"] if "soma" in cel else "inconclusivo (pré-condição)"
    H15s = {"verdadeira encaixa melhor": "a soma errada sai do lugar (como o conteúdo novo prevê)",
            "sem diferença": "a soma errada fica no lugar (como o conhecimento prevê)"}.get(rs, rs)
    return H15, H15d, H15s, atravessa


# ---------------------------------------------------------------- passo 2: validação artificial

def sintetico():
    rng = np.random.default_rng(SEMENTE)
    r, dg, dq, nn = 300, 2304, 1536, 1000
    esp = np.arange(1, r + 1) ** -0.6

    def ortho(a, b):
        q, _ = np.linalg.qr(rng.normal(size=(max(a, b), min(a, b))))
        return q if a >= b else q.T

    base, alto = 0.45, 0.75    # parte própria da verdadeira e das falsas "fora do lugar"
    # mundos: parte própria da falsa em cada célula (conta-eco, conta-novo, mundo-eco, mundo-novo)
    mundos = {
        "conhecimento": ((base, base, alto, alto), "conhecimento", "dissociação: o encaixe não vê, o detector vê"),
        "conteúdo novo": ((base, alto, base, alto), "conteúdo novo", "dissociação: o encaixe não vê, o detector vê"),
        "os dois": ((base, alto, alto, alto), "os dois", "dissociação: o encaixe não vê, o detector vê"),
        "a conta também sai do lugar": ((alto, alto, alto, alto), "os dois", "sem dissociação: o encaixe também vê"),
        "conta sem eixo": ((base, base, alto, alto), "conhecimento", "sem dissociação: nenhum dos dois vê"),
    }
    certos = total = 0
    for n_tipo in (MIN_ITENS, 300):
        for ruido in (0.3, 1.0):
            for mundo, (priv_f, espH, espD) in mundos.items():
                tipo = np.array(["conta"] * n_tipo + ["mundo"] * n_tipo + ["soma"] * n_tipo)
                n = len(tipo)
                Ag, Aq = ortho(r, dg), ortho(r, dq)
                Z = rng.normal(size=(nn, r)) * esp
                Ng = Z @ Ag + ruido * 0.05 * rng.normal(size=(nn, dg))
                Nq = Z @ Aq + ruido * 0.05 * rng.normal(size=(nn, dq))
                C = rng.normal(size=(n, r)) * esp
                t = rng.normal(size=r); t /= np.linalg.norm(t)
                s = 0.3 * np.linalg.norm(esp)
                eixo = np.where((tipo != "mundo") & (mundo == "conta sem eixo"), 0.0, 1.0)[:, None]
                # a soma segue a célula conta-novo: as duas explicações fazem a mesma previsão para elas
                pe = np.select([tipo == "conta", tipo == "mundo"], [priv_f[0], priv_f[2]], priv_f[1])[:, None]
                pn = np.select([tipo == "conta", tipo == "mundo"], [priv_f[1], priv_f[3]], priv_f[1])[:, None]
                priv = lambda p: p * rng.normal(size=(n, r)) * esp
                ruid = lambda d_: ruido * 0.05 * rng.normal(size=(n, d_))
                pV, pE, pN = priv(base), priv(pe), priv(pn)
                G = {"V": (C + eixo * s * t + pV) @ Ag + ruid(dg), "E": (C - eixo * s * t + pE) @ Ag + ruid(dg),
                     "N": (C - eixo * s * t + pN) @ Ag + ruid(dg)}
                pV, pE, pN = priv(base), priv(pe), priv(pn)
                Q = {"V": (C + eixo * s * t + pV) @ Aq + ruid(dq), "E": (C - eixo * s * t + pE) @ Aq + ruid(dq),
                     "N": (C - eixo * s * t + pN) @ Aq + ruid(dq)}
                brutos = [comparar(G, Q, Ng, Nq, tipo, rng) for _ in range(3)]
                cel = resumo(brutos, tipo, rng)
                H15, H15d, H15s, _ = decidir(cel)
                espS = ("a soma errada fica no lugar (como o conhecimento prevê)" if priv_f[1] == base
                        else "a soma errada sai do lugar (como o conteúdo novo prevê)")
                ok = [H15 == espH, H15d == espD, H15s == espS]
                certos += sum(ok); total += 3
                print(f"{n_tipo} por tipo, ruído {ruido}, {mundo:28s}: " + " ".join(
                    f"{k}={v['camadas'][0]['d']['valor']:+.3f}" for k, v in cel.items())
                      + f" | transf conta-eco={cel['conta, eco']['camadas'][0]['transf']['valor']:.2f}"
                      f" → {H15} | {H15d} | soma: {H15s.split(' (')[0]}  {'ok' if all(ok) else 'ERRO ' + str(ok)}", flush=True)
    print(f"\nacertos: {certos}/{total} rótulos   critério (≥90%): {certos >= 0.9 * total}")


# ---------------------------------------------------------------- análise

def analise(pasta, pasta_neutras, saida):
    itens = json.load(open(ARQ))["itens"]
    itens = itens[:int(os.environ.get("N_ITENS_TESTE", len(itens)))]
    rng = np.random.default_rng(SEMENTE)
    LP = {m: json.load(open(os.path.join(pasta, f"{m}-lp.json"))) for m in ("gemma", "qwen")}
    ok = sabem(itens, LP)
    tipo_todos = np.array([it["tipo"] for it in itens])
    res = {"itens": {t: int((tipo_todos == t).sum()) for t in ("conta", "mundo", "soma")},
           "sabem_os_dois": {t: int((ok & (tipo_todos == t)).sum()) for t in ("conta", "mundo", "soma")}}
    print(json.dumps(res, ensure_ascii=False))
    if min(res["sabem_os_dois"]["conta"], res["sabem_os_dois"]["mundo"]) < MIN_ITENS:
        res["conclusao"] = f"inconclusivo: menos de {MIN_ITENS} itens sabidos num dos tipos"
        print(res["conclusao"]); json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)
        return
    M = {m: np.load(os.path.join(pasta, f"{m}.npz")) for m in LP}
    N = {m: np.load(os.path.join(pasta_neutras, f"{m}.npz"))["N"] for m in LP}
    if res["sabem_os_dois"]["soma"] < MIN_ITENS:               # a soma tem a sua própria pré-condição
        ok &= tipo_todos != "soma"
    tipo = tipo_todos[ok]

    def est(m, L):
        return {c: M[m][c][L][ok].astype(np.float64) for c in ("V", "E", "N")}, N[m][L].astype(np.float64)

    brutos = []
    for Lg, Lq in CAMADAS.items():
        (G, Ng), (Q, Nq) = est("gemma", Lg), est("qwen", Lq)
        brutos.append(comparar(G, Q, Ng, Nq, tipo, rng))
    cel = resumo(brutos, tipo, rng)
    for nome, c in cel.items():
        print(f"{nome:12s}: " + "   ".join(
            f"[{Lg}→{Lq}] d={x['d']['valor']:+.4f} {x['d']['ic']} detector Qwen={x['proprio_q']['valor']:.2f} "
            f"transf={x['transf']['valor']:.2f} {x['transf']['ic']} (99% sorteados {x['aleat_99']:.2f})"
            for (Lg, Lq), x in zip(CAMADAS.items(), c["camadas"])) + f"  → {c['rotulo']}", flush=True)
    H15, H15d, H15s, atravessa = decidir(cel)
    res.update({"celulas": cel, "H15": H15, "H15d": H15d, "H15s": H15s, "detector_atravessa_conta_eco": atravessa})
    print(f"\nH15 (por que a conta errada fica no lugar): {H15}")
    print(f"H15d (encaixe × detector na conta, eco): {H15d}   detector atravessa por camada: {atravessa}")
    print(f"H15s (a soma, 23 + 45 = 71): {H15s}")
    # exploratório: diferença eco − novo pareada por item, e mundo − conta
    ex = {"novo_menos_eco": {t: [boot((r["d_novo"] - r["d_eco"])[tipo == t], rng) for r in brutos] for t in ("conta", "mundo")}}
    print("exploratório, d(novo) − d(eco) por tipo:", json.dumps(ex["novo_menos_eco"], ensure_ascii=False))
    res["exploratorio"] = ex
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)
    print(f"→ {saida}")


if __name__ == "__main__":
    passo, args = sys.argv[1], sys.argv[2:]
    {"frases": frases, "sintetico": sintetico, "pontuar": pontuar, "estados": estados, "analise": analise}[passo](*args)
