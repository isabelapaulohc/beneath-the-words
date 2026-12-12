"""Teste pré-registrado 7: o que a distância quer dizer para o modelo? Uso compartilhado × oposição.

Ver preregistro-distancia.md. Três passos, nesta ordem:
    python distancia.py corpus  ../../dados/gutenberg corpus-distancia.json   # S e checagem do corpus
    python distancia.py sintetico corpus-distancia.json                          # validação do método
    python distancia.py modelo  corpus-distancia.json resultado-distancia.json   # medição no Gemma
"""
import glob, json, math, os, re, sys, time
from collections import Counter
import numpy as np

from subespaco import FRASES  # as mesmas 20 frases por língua do pré-registro 4

CAMADAS_PRINCIPAIS = [6, 13, 20]
N_BOOT = 2000
NIVEL = 0.99
JANELA = 5
MIN_OCORR = 100
SEMENTE = 20261210

FAMILIAS = ["qualidades", "ações", "emoções", "tempo", "pessoas"]
PARES = {
    "pt": [("grande", "pequeno"), ("forte", "fraco"), ("rico", "pobre"), ("sábio", "tolo"),
           ("abrir", "fechar"), ("chegar", "partir"), ("dar", "tomar"), ("subir", "cair"),
           ("alegria", "tristeza"), ("amor", "ódio"), ("coragem", "medo"), ("calma", "raiva"),
           ("dia", "noite"), ("verão", "inverno"), ("início", "fim"), ("vida", "morte"),
           ("pai", "mãe"), ("irmão", "irmã"), ("rei", "rainha"), ("homem", "mulher")],
    "en": [("big", "small"), ("strong", "weak"), ("rich", "poor"), ("wise", "foolish"),
           ("open", "close"), ("arrive", "depart"), ("give", "take"), ("rise", "fall"),
           ("joy", "sorrow"), ("love", "hate"), ("courage", "fear"), ("calm", "anger"),
           ("day", "night"), ("summer", "winter"), ("beginning", "end"), ("life", "death"),
           ("father", "mother"), ("brother", "sister"), ("king", "queen"), ("man", "woman")],
}


def palavras(lingua):
    """40 palavras na ordem a0, b0, a1, b1, …; a unidade k é o par k, da família k // 4."""
    return [w for p in PARES[lingua] for w in p]


def ic(v):
    a = (1 - NIVEL) / 2
    return [round(float(np.quantile(v, a)), 4), round(float(np.quantile(v, 1 - a)), 4)]


# ---------------------------------------------------------------- estrutura dos pares

def pares_de(unidades):
    """unidades: índices dos pares de opostos (com repetição, no bootstrap). Devolve, para cada par
    de posições diferentes, os índices das palavras e os indicadores O (opostos) e F (mesma família)."""
    pos = [(2 * k + j, k) for k in unidades for j in (0, 1)]
    I, J, O, F = [], [], [], []
    for x in range(len(pos)):
        for y in range(x + 1, len(pos)):
            (wi, ki), (wj, kj) = pos[x], pos[y]
            if wi == wj:  # a mesma palavra sorteada duas vezes
                continue
            I.append(wi); J.append(wj)
            O.append(float(ki == kj)); F.append(float(ki // 4 == kj // 4))
    return np.array(I), np.array(J), np.array(O), np.array(F)


def grupos(S, unidades):
    I, J, O, F = pares_de(unidades)
    s = S[I, J]
    return {"opostos": float(s[O == 1].mean()), "vizinhos": float(s[(F == 1) & (O == 0)].mean()),
            "cruzados": float(s[F == 0].mean())}


# ---------------------------------------------------------------- passo 1: corpus

def texto_livro(caminho):
    t = open(caminho, encoding="utf-8", errors="ignore").read()
    a, b = t.find("*** START"), t.find("*** END")
    t = t[a if a >= 0 else 0: b if b > 0 else None]
    return re.findall(r"[a-z]+", t.lower())


def ppmi_cos(conta, n_ctx, N, alvos, vocab):
    """conta[w]: Counter de contextos; n_ctx: frequência das palavras; devolve S (alvos × alvos)."""
    idx = {c: i for i, c in enumerate(vocab)}
    V = np.zeros((len(alvos), len(vocab)))
    for a, w in enumerate(alvos):
        nw = n_ctx[w]
        for c, n in conta[w].items():
            if c in idx and nw > 0:
                pmi = math.log(n * N / (2 * JANELA * nw * n_ctx[c]))
                if pmi > 0:
                    V[a, idx[c]] = pmi
    nrm = np.linalg.norm(V, axis=1, keepdims=True)
    V = V / np.where(nrm > 0, nrm, 1)
    return V @ V.T


def corpus(pasta, saida):
    alvos = palavras("en")
    alvo_set = set(alvos)
    livros = sorted(glob.glob(os.path.join(pasta, "*.txt")))
    total_conta = {w: Counter() for w in alvos}
    total_freq = Counter()
    por_livro = []
    for caminho in livros:
        toks = texto_livro(caminho)
        freq = Counter(toks)
        conta = {w: Counter() for w in alvos}
        for i, t in enumerate(toks):
            if t in alvo_set:
                conta[t].update(toks[max(0, i - JANELA):i] + toks[i + 1:i + 1 + JANELA])
        total_freq.update(freq)
        for w in alvos:
            total_conta[w].update(conta[w])
        por_livro.append((os.path.basename(caminho), len(toks), freq, conta))
        print(f"  {os.path.basename(caminho):12s} {len(toks):8d} palavras", flush=True)
    N = sum(total_freq.values())
    vocab = sorted(c for c, n in total_freq.items() if n >= MIN_OCORR)
    S = ppmi_cos(total_conta, total_freq, N, alvos, vocab)

    ocorr = {w: total_freq[w] for w in alvos}
    unidades = [k for k in range(20) if ocorr[alvos[2 * k]] >= MIN_OCORR and ocorr[alvos[2 * k + 1]] >= MIN_OCORR]
    fora = [PARES["en"][k] for k in range(20) if k not in unidades]

    rng = np.random.default_rng(SEMENTE)
    obs = grupos(S, unidades)
    boot = [grupos(S, rng.choice(unidades, len(unidades))) for _ in range(N_BOOT)]
    dif = {f"{g}_menos_cruzados": {"valor": round(obs[g] - obs["cruzados"], 4),
                                   "ic": ic([b[g] - b["cruzados"] for b in boot])} for g in ("opostos", "vizinhos")}
    distinguiveis = any(not (d["ic"][0] <= 0 <= d["ic"][1]) for d in dif.values())

    livro_a_livro = []
    for nome, n, freq, conta in por_livro:
        Sl = ppmi_cos(conta, freq, n, alvos, [c for c in vocab if freq[c] > 0])
        livro_a_livro.append({"livro": nome, "palavras": n, **{k: round(v, 4) for k, v in grupos(Sl, unidades).items()}})

    print(f"\ncorpus: {len(livros)} livros, {N} palavras, {len(vocab)} contextos com ≥{MIN_OCORR} ocorrências")
    print("pares fora (alguma palavra com <100 ocorrências):", fora or "nenhum")
    print(f"S médio: opostos {obs['opostos']:.3f}  vizinhos {obs['vizinhos']:.3f}  famílias diferentes {obs['cruzados']:.3f}")
    for k, d in dif.items():
        print(f"  {k}: {d['valor']:+.3f} ic99={d['ic']}")
    print(f"grupos distinguíveis: {distinguiveis}  → {'seguir para a validação' if distinguiveis else 'PARAR o teste'}")
    print("\nlivro a livro (S médio: opostos / vizinhos / famílias diferentes):")
    for l in livro_a_livro:
        print(f"  {l['livro']:12s} {l['palavras']:8d}  {l['opostos']:.3f} / {l['vizinhos']:.3f} / {l['cruzados']:.3f}")
    with open(saida, "w") as fh:
        json.dump({"palavras": alvos, "ocorrencias": ocorr, "unidades": unidades, "pares_fora": fora,
                   "N": N, "n_contextos": len(vocab), "S": np.round(S, 6).tolist(),
                   "grupos": {k: round(v, 4) for k, v in obs.items()}, "diferencas": dif,
                   "distinguiveis": distinguiveis, "livro_a_livro": livro_a_livro}, fh, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- medidas no espaço

def distancias(C):
    """C: centroides (40 × d). Subtrai a média das palavras e devolve d = 1 − cos (40 × 40)."""
    C = C - C.mean(0)
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    return 1 - C @ C.T


def betas(D, S, unidades):
    I, J, O, F = pares_de(unidades)
    s = S[I, J]
    s = (s - s.mean()) / s.std()
    X = np.c_[np.ones_like(s), s, O, F]
    b, *_ = np.linalg.lstsq(X, D[I, J], rcond=None)
    return b[1], b[2], b[3]


def regressao(D, S, unidades, rng, n_boot=N_BOOT):
    obs = betas(D, S, unidades)
    bs = np.array([betas(D, S, rng.choice(unidades, len(unidades))) for _ in range(n_boot)])
    out = {n: {"valor": round(float(obs[i]), 4), "ic": ic(bs[:, i])} for i, n in enumerate(("beta_S", "beta_O", "beta_F"))}
    s_neg = out["beta_S"]["ic"][1] < 0
    o_pos = out["beta_O"]["ic"][0] > 0
    out["rotulo"] = {(True, False): "uso", (True, True): "uso e oposição",
                     (False, True): "oposição", (False, False): "indefinido"}[(s_neg, o_pos)]
    return out


def razao_o(D, unidades):
    I, J, O, F = pares_de(unidades)
    d = D[I, J]
    return float(d[O == 1].mean() / d[(F == 1) & (O == 0)].mean())


def medir_o(X, unidades, rng, n_boot=N_BOOT):
    """X: (frases × 40 × d). o nos centroides, com bootstrap sobre as frases."""
    T = X.shape[0]
    obs = razao_o(distancias(X.mean(0)), unidades)
    bs = [razao_o(distancias(X[rng.integers(0, T, T)].mean(0)), unidades) for _ in range(n_boot)]
    return {"valor": round(obs, 4), "ic": ic(bs)}


def apoio(rotulos, alvo):
    conflito = {"uso": {"oposição", "uso e oposição"}, "oposição": {"uso", "uso e oposição"}}[alvo]
    return rotulos.count(alvo) >= 2 and not any(r in conflito for r in rotulos)


# ---------------------------------------------------------------- passo 2: validação sintética

def sintetico(arq_corpus):
    cp = json.load(open(arq_corpus))
    S, unidades = np.array(cp["S"]), cp["unidades"]
    rng = np.random.default_rng(SEMENTE)
    D, T, n = 2304, 20, 40

    w, V = np.linalg.eigh(S)
    base_S = V * np.sqrt(np.clip(w, 0, None))  # vetores com produto interno ≈ S (norma ≈ 1)

    def mundo(tipo, empurrao, familia):
        Q, _ = np.linalg.qr(rng.normal(size=(D, n + 30)))
        if tipo in ("só uso", "uso e oposição"):
            W = base_S @ Q[:, :n].T
        else:
            W = rng.normal(size=(n, D)) / np.sqrt(D)
        fam = Q[:, n:n + 5].T  # uma direção por família, ruído que a regressão deve absorver
        W = W + familia * fam[np.arange(n) // 8]
        if tipo in ("uso e oposição", "só oposição"):
            for k in range(20):
                u = Q[:, n + 5 + k]
                W[2 * k] += empurrao * u
                W[2 * k + 1] -= empurrao * u
        return W

    def gerar(W, ruido_item, ruido_frase):
        item = W + ruido_item * rng.normal(size=(n, D)) / np.sqrt(D)
        frase = rng.normal(size=(T, 1, D))
        return item[None] + 3 * frase + ruido_frase * rng.normal(size=(T, n, D)) / np.sqrt(D)

    casos = [("só uso", "uso"), ("uso e oposição", "uso e oposição"),
             ("só oposição", "oposição"), ("palavras ao acaso", "indefinido")]
    acertos = total = oposicao_como_uso = 0
    for tipo, previsto in casos:
        for ri in (0.3, 0.6, 1.0):
            for rf in (0.5, 1.5):
                for familia in (0.0, 0.5):
                    for _ in range(3):
                        X = gerar(mundo(tipo, 0.6, familia), ri, rf)
                        r = regressao(distancias(X.mean(0)), S, unidades, rng, 300)
                        ok = r["rotulo"] == previsto
                        acertos += ok; total += 1
                        oposicao_como_uso += "oposição" in tipo and r["rotulo"] == "uso"
                    o = razao_o(distancias(X.mean(0)), unidades)
                    print(f"{tipo:18s} ruído de palavra {ri} · de frase {rf} · família {familia}: "
                          f"β_S={r['beta_S']['valor']:+.3f} {r['beta_S']['ic']} β_O={r['beta_O']['valor']:+.3f} "
                          f"{r['beta_O']['ic']} o={o:.2f} → {r['rotulo']} {'ok' if ok else 'ERRO'} (último de 3)", flush=True)
    print(f"\nacertos: {acertos}/{total} ({100 * acertos / total:.0f}%)   mundos com oposição lidos como uso: {oposicao_como_uso}")
    print(f"critério (≥90% e nenhum com oposição lido como uso): {acertos >= 0.9 * total and oposicao_como_uso == 0}")


# ---------------------------------------------------------------- passo 3: teste no modelo

def modelo(arq_corpus, saida):
    import torch
    from transformers import AutoModel, AutoTokenizer

    cp = json.load(open(arq_corpus))
    S, unidades = np.array(cp["S"]), cp["unidades"]
    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tok.padding_side = "right"
    mdl = AutoModel.from_pretrained("google/gemma-2-2b", dtype=torch.float32)
    mdl.eval()
    todas = list(range(mdl.config.num_hidden_layers + 1))

    def medir(frases, ws):
        """Representação de cada palavra em cada frase: média do fluxo residual nos tokens da palavra."""
        textos, spans = [], []
        for f in frases:
            for w in ws:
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
        return out.reshape(len(todas), len(frases), len(ws), -1)

    rng = np.random.default_rng(SEMENTE)
    t0 = time.time()
    resultado = {"n_boot": N_BOOT, "nivel": NIVEL, "unidades_en": unidades, "linguas": {}}
    for lingua in PARES:
        uni = unidades if lingua == "en" else list(range(20))
        reps = medir(FRASES[lingua], palavras(lingua))  # camadas × frases × palavras × d
        print(f"{lingua}: medido em {time.time() - t0:.0f}s", flush=True)
        camadas = []
        for L in todas:
            X = reps[L].astype(np.float64)
            Dm = distancias(X.mean(0))
            linha = {"camada": L, "o": medir_o(X, uni, rng) if L in CAMADAS_PRINCIPAIS else
                     {"valor": round(razao_o(Dm, uni), 4)}}
            if lingua == "en":
                linha["regressao"] = regressao(Dm, S, uni, rng) if L in CAMADAS_PRINCIPAIS else \
                    {n: round(float(v), 4) for n, v in zip(("beta_S", "beta_O", "beta_F"), betas(Dm, S, uni))}
            # exploratório: o família por família
            linha["o_por_familia"] = {f: round(razao_o(Dm, [k for k in uni if k // 4 == i]), 3)
                                      for i, f in enumerate(FAMILIAS) if sum(k // 4 == i for k in uni) >= 2}
            camadas.append(linha)
        principais = [c for c in camadas if c["camada"] in CAMADAS_PRINCIPAIS]
        res_l = {"camadas": camadas,
                 "H7a_apoio": sum(c["o"]["ic"][1] < 1 for c in principais) >= 2}
        print(f"\n[{lingua}]")
        for c in principais:
            txt = f"  camada {c['camada']:2d}: o={c['o']['valor']:.3f} ic={c['o']['ic']}"
            if lingua == "en":
                r = c["regressao"]
                txt += (f"  β_S={r['beta_S']['valor']:+.4f} {r['beta_S']['ic']}  β_O={r['beta_O']['valor']:+.4f} "
                        f"{r['beta_O']['ic']}  β_F={r['beta_F']['valor']:+.4f} → {r['rotulo']}")
            print(txt, flush=True)
        if lingua == "en":
            rot = [c["regressao"]["rotulo"] for c in principais]
            res_l["H7_apoio"] = apoio(rot, "uso")
            res_l["H7linha_apoio"] = apoio(rot, "oposição")
            print("  β_O por camada (exploratório): " +
                  " ".join(f"{c['camada']}:{(c['regressao']['beta_O']['valor'] if isinstance(c['regressao']['beta_O'], dict) else c['regressao']['beta_O']):+.3f}"
                           for c in camadas))
        resultado["linguas"][lingua] = res_l
    en = resultado["linguas"]["en"]
    print(f"\napoio a H7 (uso): {en['H7_apoio']}   apoio a H7' (oposição): {en['H7linha_apoio']}   "
          f"apoio a H7a: pt={resultado['linguas']['pt']['H7a_apoio']} en={en['H7a_apoio']}")
    with open(saida, "w") as fh:
        json.dump(resultado, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "corpus":
        corpus(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "sintetico":
        sintetico(sys.argv[2])
    else:
        modelo(sys.argv[2], sys.argv[3])
