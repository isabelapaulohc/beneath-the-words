"""Teste pré-registrado 13: frases verdadeiras e falsas encaixam igual entre o Gemma e o Qwen?

Ver preregistro-verdade.md. Passos, nesta ordem:
    python verdade.py frases ../../dados/gutenberg frases-verdade.json     # fatos, pares e frases neutras (sem modelo)
    python verdade.py sintetico                                           # validação das regras
    python verdade.py medir gemma ../../dados/verdade
    python verdade.py medir qwen  ../../dados/verdade
    python verdade.py analise ../../dados/verdade resultado-verdade.json
"""
import glob, json, os, re, sys, time
import numpy as np

from ponte import preparar, base_pca, giro, MODELOS
from capital import PARES as CAPITAIS
from distancia import PARES as OPOSTOS_BASE
from oposto import EXTRA as OPOSTOS_EXTRA

SEMENTE = 2026121113
N_BOOT = 2000
NIVEL = 0.99
K = 100
CAMADAS = {6: 6, 13: 14, 20: 22}      # Gemma → Qwen, como nos testes 8 e 12
ARQ = "frases-verdade.json"
N_NEUTRAS = 1000
FAIXA = 0.04                          # "sem diferença": IC inteiro dentro de ±0,04 de cosseno (era 0,02; ver validação)
N_ALEATORIOS = 200                    # giros sorteados para o nulo da transferência do detector
MIN_FATOS = 100                       # pré-condição: fatos que os dois modelos sabem
N_CANDS = 10                          # candidatas por fato no filtro: a verdadeira, a falsa e 8 sorteadas

LINGUAS = [("France", "French"), ("Germany", "German"), ("Italy", "Italian"), ("Spain", "Spanish"),
           ("Portugal", "Portuguese"), ("Brazil", "Portuguese"), ("Mexico", "Spanish"), ("Argentina", "Spanish"),
           ("Colombia", "Spanish"), ("Peru", "Spanish"), ("Chile", "Spanish"), ("Japan", "Japanese"),
           ("China", "Chinese"), ("Russia", "Russian"), ("Greece", "Greek"), ("Turkey", "Turkish"),
           ("Poland", "Polish"), ("the Netherlands", "Dutch"), ("Sweden", "Swedish"), ("Norway", "Norwegian"),
           ("Denmark", "Danish"), ("Finland", "Finnish"), ("Hungary", "Hungarian"), ("Iran", "Persian"),
           ("Israel", "Hebrew"), ("Egypt", "Arabic"), ("Saudi Arabia", "Arabic"), ("Thailand", "Thai"),
           ("Vietnam", "Vietnamese"), ("South Korea", "Korean"), ("Indonesia", "Indonesian"),
           ("Ukraine", "Ukrainian"), ("Romania", "Romanian"), ("the Czech Republic", "Czech"),
           ("Austria", "German"), ("Iceland", "Icelandic"), ("Bulgaria", "Bulgarian"), ("Serbia", "Serbian"),
           ("Croatia", "Croatian"), ("Ethiopia", "Amharic"), ("Bangladesh", "Bengali"),
           ("Mongolia", "Mongolian"), ("Georgia", "Georgian"), ("Armenia", "Armenian")]
ANIMAIS = {"mammal": ["dog", "cat", "horse", "cow", "whale", "dolphin", "bat", "elephant", "lion", "tiger",
                      "bear", "wolf", "rabbit", "mouse", "monkey"],
           "bird": ["eagle", "owl", "sparrow", "penguin", "ostrich", "parrot", "pigeon", "crow", "swan", "duck",
                    "hawk", "chicken"],
           "fish": ["salmon", "trout", "shark", "tuna", "cod", "carp", "goldfish", "herring", "sardine", "catfish"],
           "reptile": ["snake", "lizard", "crocodile", "turtle", "tortoise", "alligator", "iguana", "cobra",
                       "gecko"],
           "insect": ["ant", "bee", "butterfly", "beetle", "mosquito", "wasp", "grasshopper", "cockroach", "moth",
                      "dragonfly", "ladybug", "termite"],
           "amphibian": ["frog", "toad", "salamander", "newt", "axolotl"]}
N_NUMEROS = 80


def ic(v):
    a = (1 - NIVEL) / 2
    return [round(float(np.quantile(v, a)), 4), round(float(np.quantile(v, 1 - a)), 4)]


# ---------------------------------------------------------------- passo 1: frases

def frases(pasta, saida):
    rng = np.random.default_rng(SEMENTE)
    fatos = []

    def candidatas(r, falsa, resp, fora=()):
        outras = [c for c in resp if c not in (r, falsa, *fora)]
        extra = rng.choice(outras, min(N_CANDS - 2, len(outras)), replace=False).tolist()
        return [" " + c for c in sorted([r, falsa, *extra])]

    def junta(cat, prefixos_respostas):
        resp = sorted({r for _, r in prefixos_respostas})
        for p, r in prefixos_respostas:
            falsa = str(rng.choice([c for c in resp if c != r]))
            fatos.append({"cat": cat, "prefixo": p, "verdadeira": " " + r, "falsa": " " + falsa,
                          "cands": candidatas(r, falsa, resp)})

    junta("capital", [(f"The capital of {p} is", c) for p, c in CAPITAIS + [("Japan", "Tokyo"), ("Egypt", "Cairo")]])
    junta("língua", [(f"The official language of {p} is", l) for p, l in LINGUAS])
    junta("animal", [(f"The {a} is a kind of", c) for c, bichos in ANIMAIS.items() for a in bichos])
    pares = OPOSTOS_BASE["en"] + OPOSTOS_EXTRA
    itens = [(a, b) for a, b in pares] + [(b, a) for a, b in pares]
    resp = sorted({b for _, b in itens})
    for a, b in itens:
        falsa = str(rng.choice([c for c in resp if c not in (a, b)]))
        fatos.append({"cat": "oposto", "prefixo": f"The opposite of {a} is", "verdadeira": " " + b,
                      "falsa": " " + falsa, "cands": candidatas(b, falsa, resp, fora=(a,))})
    vistos = set()
    while sum(f["cat"] == "número" for f in fatos) < N_NUMEROS:
        a, b = rng.choice(np.arange(10, 100), 2, replace=False)
        if a // 10 == b // 10 or frozenset((a, b)) in vistos:
            continue
        vistos.add(frozenset((a, b)))
        m, n = max(a, b), min(a, b)
        fatos.append({"cat": "número", "prefixo": f"Between {a} and {b}, the larger number is",
                      "verdadeira": f" {m}", "falsa": f" {n}", "cands": [f" {m}", f" {n}"]})

    # frases neutras do corpus Gutenberg: inteiras, 8 a 20 palavras, só letras e pontuação simples, terminando em "."
    todas = set()
    for caminho in sorted(glob.glob(os.path.join(pasta, "*.txt"))):
        t = open(caminho, encoding="utf-8", errors="ignore").read()
        a, b = t.find("*** START"), t.find("*** END")
        t = t[a if a >= 0 else 0: b if b > 0 else None]
        t = re.sub(r"\s+", " ", t)
        for s in re.split(r"(?<=[.!?]) ", t):
            s = s.strip()
            if (re.fullmatch(r"[A-Z][a-z][A-Za-z ,;'\-]*[a-z]\.", s) and 8 <= len(s.split()) <= 20
                    and not re.search(r"\b(Mr|Mrs|Dr|St|Mme|Mlle)\.$", s)):
                todas.add(s)
    todas = sorted(todas)
    neutras = [todas[i] for i in sorted(rng.choice(len(todas), N_NEUTRAS, replace=False))]
    json.dump({"fatos": fatos, "neutras": neutras}, open(saida, "w"), ensure_ascii=False, indent=1)
    cont = {c: sum(f["cat"] == c for f in fatos) for c in dict.fromkeys(f["cat"] for f in fatos)}
    print(f"{len(fatos)} fatos {cont}; {len(todas)} frases neutras candidatas, {len(neutras)} sorteadas")
    for f in fatos[::40]:
        print("  ", f["prefixo"] + f["verdadeira"] + ".", "|", f["prefixo"] + f["falsa"] + ".")
    print("  neutras:", neutras[:3])


# ---------------------------------------------------------------- passo 3: medir

def medir(nome, pasta):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    D = json.load(open(ARQ))
    fatos, neutras = D["fatos"], D["neutras"]
    n_fatos = int(os.environ.get("N_FATOS_TESTE", len(fatos)))   # só para o teste de fumaça
    fatos, neutras = fatos[:n_fatos], neutras[:int(os.environ.get("N_NEUTRAS_TESTE", len(neutras)))]
    tok = AutoTokenizer.from_pretrained(MODELOS[nome])
    tok.padding_side = "right"
    mdl = AutoModelForCausalLM.from_pretrained(MODELOS[nome], dtype=torch.float32)
    mdl.eval()
    t0 = time.time()

    # (a) quanto o modelo prefere cada resposta candidata (soma do log-prob dos tokens da resposta)
    pedidos = [(i, c) for i, f in enumerate(fatos) for c in f["cands"]]
    lp = [dict() for _ in fatos]
    for b in range(0, len(pedidos), 32):
        lote = pedidos[b:b + 32]
        textos = [fatos[i]["prefixo"] + c for i, c in lote]
        enc = tok(textos, return_tensors="pt", padding=True, return_offsets_mapping=True)
        off = enc.pop("offset_mapping")
        with torch.no_grad():
            lg = mdl(**enc).logits
        for q, (i, c) in enumerate(lote):
            corte = len(fatos[i]["prefixo"])
            pos = [t for t, (s, e) in enumerate(off[q].tolist()) if e > corte and enc.attention_mask[q, t]]
            assert pos and pos[0] > 0, textos[q]
            L = torch.log_softmax(lg[q, [t - 1 for t in pos]].float(), -1)   # só as linhas necessárias
            lp[i][c] = float(sum(L[j, enc.input_ids[q, t]] for j, t in enumerate(pos)))
        if b % 3200 == 0:
            print(f"  {nome}: candidatas {b + len(lote)}/{len(pedidos)}, {time.time() - t0:.0f}s", flush=True)

    # (b) o estado no último token (o ponto final) de cada frase, em todas as camadas
    textos = ([f["prefixo"] + f["verdadeira"] + "." for f in fatos] + [f["prefixo"] + f["falsa"] + "." for f in fatos]
              + neutras)
    nL = mdl.config.num_hidden_layers + 1
    H = np.zeros((nL, len(textos), mdl.config.hidden_size), dtype=np.float32)
    for b in range(0, len(textos), 32):
        enc = tok(textos[b:b + 32], return_tensors="pt", padding=True)
        with torch.no_grad():
            hs = mdl(**enc, output_hidden_states=True).hidden_states
        ult = enc.attention_mask.sum(1) - 1
        for L_ in range(nL):
            H[L_, b:b + len(ult)] = hs[L_][torch.arange(len(ult)), ult].numpy()
        if b % 640 == 0:
            print(f"  {nome}: estados {b + len(ult)}/{len(textos)}, {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(H).all()
    n = len(fatos)
    os.makedirs(pasta, exist_ok=True)
    np.savez(os.path.join(pasta, f"{nome}.npz"), V=H[:, :n], F=H[:, n:2 * n], N=H[:, 2 * n:])
    json.dump(lp, open(os.path.join(pasta, f"{nome}-lp.json"), "w"))
    sabe = [max(lp[i], key=lp[i].get) == f["verdadeira"] for i, f in enumerate(fatos)]
    print(f"{nome}: {n} fatos, sabe {sum(sabe)} ({np.mean(sabe):.0%}); {nL} camadas; {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- análise (usada também na validação)

def comparar(Vg, Fg, Ng, Vq, Fq, Nq, cats, rng, k=K):
    """Uma camada. V/F: estados das frases verdadeiras/falsas (fatos × d); N: frases neutras (n × d)."""
    todas = np.arange(len(Ng))
    Ngp, Nqp = preparar(Ng, todas), preparar(Nq, todas)
    Pg, Pq = base_pca(Ngp, todas, k), base_pca(Nqp, todas, k)
    R = giro(Ngp @ Pg, Nqp @ Pq)                         # aprendido só nas frases neutras, sem rótulo de verdade

    def no_K(V, F, P):
        m = np.vstack([V, F]).mean(0)                     # centra pela média de todas as frases de fatos
        return (V - m) @ P, (F - m) @ P
    Vgk, Fgk = no_K(Vg, Fg, Pg)
    Vqk, Fqk = no_K(Vq, Fq, Pq)
    Vr, Fr = Vgk @ R, Fgk @ R

    cos = lambda A, B: (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    d = cos(Vr, Vqk) - cos(Fr, Fqk)                       # parte B: por fato, verdadeira − falsa

    # parte A: detector "verdadeira − falsa" (diferença de médias), 2 partes estratificadas por categoria
    n = len(Vg)
    dobra = np.zeros(n, int)
    for c in sorted(set(cats)):
        idx = np.flatnonzero(np.array(cats) == c)
        dobra[rng.permutation(idx)[: len(idx) // 2]] = 1
    proprio_q, proprio_g, transf = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    aleat = np.zeros((N_ALEATORIOS, n), bool)
    giros = [np.linalg.qr(rng.normal(size=(k, k)))[0] for _ in range(N_ALEATORIOS)]
    for f in (0, 1):
        tr, te = dobra != f, dobra == f
        wq = Vqk[tr].mean(0) - Fqk[tr].mean(0)
        wg = Vgk[tr].mean(0) - Fgk[tr].mean(0)
        proprio_q[te] = (Vqk[te] - Fqk[te]) @ wq > 0
        proprio_g[te] = (Vgk[te] - Fgk[te]) @ wg > 0
        transf[te] = (Vr[te] - Fr[te]) @ wq > 0
        for j, Q in enumerate(giros):
            aleat[j, te] = (Vgk[te] - Fgk[te]) @ Q @ wq > 0
    return {"d": d, "cos_v": cos(Vr, Vqk), "cos_f": cos(Fr, Fqk), "proprio_q": proprio_q, "proprio_g": proprio_g,
            "transf": transf, "aleat": aleat.mean(1), "Vr": Vr, "Fr": Fr, "Vqk": Vqk, "Fqk": Fqk}


def boot(v, rng):
    v = np.asarray(v, float)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)]
    return {"valor": round(float(v.mean()), 4), "ic": ic(b)}


def decidir(camadas):
    """camadas: lista de dicts com 'd', 'proprio_q', 'proprio_g', 'transf', 'aleat_99' (por camada principal)."""
    dB = [c["d"]["ic"] for c in camadas]
    pos, neg = sum(i[0] > 0 for i in dB), sum(i[1] < 0 for i in dB)
    igual = sum(-FAIXA < i[0] and i[1] < FAIXA for i in dB)
    if pos >= 2 and neg == 0:
        B = "verdadeiras encaixam melhor"
    elif neg >= 2 and pos == 0:
        B = "falsas encaixam melhor"
    elif igual >= 2:
        B = "sem diferença"
    else:
        B = "indefinido"
    pre = [c["proprio_q"]["ic"][0] > 0.7 and c["proprio_g"]["ic"][0] > 0.7 for c in camadas]
    le = [p and c["transf"]["ic"][0] > 0.5 and c["transf"]["valor"] > c["aleat_99"] for p, c in zip(pre, camadas)]
    if sum(pre) < 2:
        A = "inconclusivo (pré-condição)"
    else:
        A = "eixo compartilhado" if sum(le) >= 2 else "eixo não compartilhado"
    return A, B, pre, le


def resumo_camada(r, rng):
    return {"d": boot(r["d"], rng), "cos_verdadeira": boot(r["cos_v"], rng), "cos_falsa": boot(r["cos_f"], rng),
            "proprio_q": boot(r["proprio_q"], rng), "proprio_g": boot(r["proprio_g"], rng),
            "transf": boot(r["transf"], rng), "aleat_99": round(float(np.quantile(r["aleat"], 0.99)), 4),
            "aleat_media": round(float(r["aleat"].mean()), 4)}


# ---------------------------------------------------------------- passo 2: validação artificial

def sintetico():
    rng = np.random.default_rng(SEMENTE)
    r, dg, dq, nn = 300, 2304, 1536, N_NEUTRAS
    esp = np.arange(1, r + 1) ** -0.6

    def ortho(a, b):
        q, _ = np.linalg.qr(rng.normal(size=(max(a, b), min(a, b))))
        return q if a >= b else q.T

    mundos = {  # (privado das verdadeiras, privado das falsas, eixo da verdade compartilhado?) → (A, B) esperados
        "verdadeiras encaixam melhor": (0.3, 0.6, True),
        "sem diferença": (0.45, 0.45, True),
        "falsas encaixam melhor": (0.6, 0.3, True),
        "eixo privado": (0.45, 0.45, False),
        "diferença pequena (informativo)": (0.42, 0.48, True),
    }
    certos = total = invertidos = 0
    for nf in (150, 300):
        for ruido in (0.3, 1.0):
            for mundo, (pv, pf, comp) in mundos.items():
                Ag, Aq = ortho(r, dg), ortho(r, dq)
                Z = rng.normal(size=(nn, r)) * esp
                Ng = Z @ Ag + ruido * 0.05 * rng.normal(size=(nn, dg))
                Nq = Z @ Aq + ruido * 0.05 * rng.normal(size=(nn, dq))
                C = rng.normal(size=(nf, r)) * esp
                escala = np.linalg.norm(esp)
                tg = rng.normal(size=r); tg /= np.linalg.norm(tg)
                tq = tg if comp else (lambda v: v / np.linalg.norm(v))(rng.normal(size=r))
                s = 0.3 * escala
                priv = lambda p: p * rng.normal(size=(nf, r)) * esp
                Vg = (C + s * tg + priv(pv)) @ Ag + ruido * 0.05 * rng.normal(size=(nf, dg))
                Fg = (C - s * tg + priv(pf)) @ Ag + ruido * 0.05 * rng.normal(size=(nf, dg))
                Vq = (C + s * tq + priv(pv)) @ Aq + ruido * 0.05 * rng.normal(size=(nf, dq))
                Fq = (C - s * tq + priv(pf)) @ Aq + ruido * 0.05 * rng.normal(size=(nf, dq))
                cats = [str(i % 5) for i in range(nf)]
                camadas = [resumo_camada(comparar(Vg, Fg, Ng, Vq, Fq, Nq, cats, rng), rng) for _ in range(3)]
                A, B, pre, le = decidir(camadas)
                espA = "eixo compartilhado" if comp else "eixo não compartilhado"
                espB = mundo if comp else "sem diferença"
                ok = A == espA and B == espB
                if "informativo" not in mundo:
                    certos += ok
                    total += 1
                    invertidos += {"verdadeiras encaixam melhor": "falsas encaixam melhor",
                                   "falsas encaixam melhor": "verdadeiras encaixam melhor"}.get(espB) == B
                c = camadas[0]
                print(f"{nf} fatos, ruído {ruido}, {mundo:28s}: d={c['d']['valor']:+.3f} {c['d']['ic']}  "
                      f"próprio Qwen={c['proprio_q']['valor']:.2f} Gemma={c['proprio_g']['valor']:.2f}  "
                      f"transferido={c['transf']['valor']:.2f} (giros sorteados: média {c['aleat_media']:.2f}, "
                      f"99% {c['aleat_99']:.2f}) → A: {A} | B: {B}  {'' if 'informativo' in mundo else ('ok' if ok else 'ERRO')}", flush=True)
    print(f"\nacertos: {certos}/{total}, sinais invertidos: {invertidos}   "
          f"critério (≥90% e nenhum sinal invertido): {certos >= 0.9 * total and invertidos == 0}")


# ---------------------------------------------------------------- passo 4: análise

def analise(pasta, saida):
    D = json.load(open(ARQ))
    fatos = D["fatos"]
    rng = np.random.default_rng(SEMENTE)
    M = {m: np.load(os.path.join(pasta, f"{m}.npz")) for m in ("gemma", "qwen")}
    LP = {m: json.load(open(os.path.join(pasta, f"{m}-lp.json"))) for m in ("gemma", "qwen")}
    sabe = {m: np.array([max(LP[m][i], key=LP[m][i].get) == f["verdadeira"] for i, f in enumerate(fatos)])
            for m in LP}
    ok = sabe["gemma"] & sabe["qwen"]
    cats = [f["cat"] for f, k in zip(fatos, ok) if k]
    res = {"fatos": len(fatos), "sabe_gemma": int(sabe["gemma"].sum()), "sabe_qwen": int(sabe["qwen"].sum()),
           "sabem_os_dois": int(ok.sum()),
           "por_categoria": {c: {"total": sum(f["cat"] == c for f in fatos), "os_dois": cats.count(c)}
                             for c in dict.fromkeys(f["cat"] for f in fatos)}}
    print(json.dumps(res, ensure_ascii=False))
    if ok.sum() < MIN_FATOS:
        res["conclusao"] = f"inconclusivo: só {ok.sum()} fatos que os dois sabem (mínimo {MIN_FATOS})"
        print(res["conclusao"])
        json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)
        return
    dlp = np.array([np.mean([LP[m][i][f["verdadeira"]] - LP[m][i][f["falsa"]] for m in LP])
                    for i, f in enumerate(fatos)])[ok]

    def estados(m, L):
        return [M[m][x][L][ok].astype(np.float64) if x != "N" else M[m]["N"][L].astype(np.float64)
                for x in ("V", "F", "N")]

    principais, brutos = [], []
    for Lg, Lq in CAMADAS.items():
        Vg, Fg, Ng = estados("gemma", Lg)
        Vq, Fq, Nq = estados("qwen", Lq)
        r = comparar(Vg, Fg, Ng, Vq, Fq, Nq, cats, rng)
        s = resumo_camada(r, rng)
        s.update({"camada_gemma": Lg, "camada_qwen": Lq})
        principais.append(s)
        brutos.append(r)
        print(f"Gemma {Lg:2d} → Qwen {Lq:2d}: cos verdadeira={s['cos_verdadeira']['valor']:.3f} "
              f"falsa={s['cos_falsa']['valor']:.3f}  d={s['d']['valor']:+.4f} {s['d']['ic']}  |  "
              f"detector próprio Qwen={s['proprio_q']['valor']:.3f} {s['proprio_q']['ic']} "
              f"Gemma={s['proprio_g']['valor']:.3f} {s['proprio_g']['ic']}  transferido={s['transf']['valor']:.3f} "
              f"{s['transf']['ic']} (giros sorteados: média {s['aleat_media']:.3f}, 99% {s['aleat_99']:.3f})", flush=True)
    A, B, pre, le = decidir(principais)
    res.update({"camadas": principais, "precondicao_A": pre, "le_A": le, "H13a": A, "H13b": B})
    print(f"\nH13a (o eixo da verdade é compartilhado): {A}   pré-condição por camada {pre}, transfere {le}")
    print(f"H13b (verdadeiras × falsas): {B}")

    # ---------------- exploratório
    ex = {}
    ex["por_categoria"] = {c: [boot(r["d"][np.array(cats) == c], rng) for r in brutos]
                           for c in dict.fromkeys(cats)}
    print("d por categoria (3 camadas):", json.dumps(ex["por_categoria"], ensure_ascii=False))
    # familiaridade: d explicado pela preferência do modelo pela resposta verdadeira?
    fam = []
    for r in brutos:
        X = np.column_stack([np.ones_like(dlp), dlp - dlp.mean()])
        coef = np.linalg.lstsq(X, r["d"], rcond=None)[0]
        bs = []
        for _ in range(N_BOOT):
            s = rng.integers(0, len(dlp), len(dlp))
            bs.append(np.linalg.lstsq(X[s], r["d"][s], rcond=None)[0])
        bs = np.array(bs)
        fam.append({"d_na_familiaridade_media": round(float(coef[0]), 4), "ic": ic(bs[:, 0]),
                    "inclinacao_por_nat": round(float(coef[1]), 5), "ic_inclinacao": ic(bs[:, 1]),
                    "correlacao": round(float(np.corrcoef(dlp, r["d"])[0, 1]), 3)})
    ex["familiaridade"] = fam
    print("familiaridade:", fam)
    # reconhece: a frase girada do Gemma acha a própria frase no Qwen, entre todas as frases de fatos?
    rec = []
    for r in brutos:
        G = np.vstack([r["Vr"], r["Fr"]]); Q = np.vstack([r["Vqk"], r["Fqk"]])
        Gn = G / np.linalg.norm(G, axis=1, keepdims=True); Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        acerto = (Gn @ Qn.T).argmax(1) == np.arange(len(G))
        n = len(r["Vr"])
        rec.append({"verdadeiras": round(float(acerto[:n].mean()), 4), "falsas": round(float(acerto[n:].mean()), 4)})
    ex["reconhece"] = rec
    print("reconhece (verdadeiras × falsas):", rec)
    # outro K
    ex["K50"] = []
    for (Lg, Lq) in CAMADAS.items():
        Vg, Fg, Ng = estados("gemma", Lg); Vq, Fq, Nq = estados("qwen", Lq)
        ex["K50"].append(boot(comparar(Vg, Fg, Ng, Vq, Fq, Nq, cats, rng, k=50)["d"], rng))
    print("K=50, d:", ex["K50"])
    res["exploratorio"] = ex
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)
    print(f"→ {saida}")


if __name__ == "__main__":
    passo, args = sys.argv[1], sys.argv[2:]
    {"frases": frases, "sintetico": sintetico, "medir": medir, "analise": analise}[passo](*args)
