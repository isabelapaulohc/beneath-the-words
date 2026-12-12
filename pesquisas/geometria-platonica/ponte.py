"""Teste pré-registrado 8: um giro basta para o Qwen ler o pensamento do Gemma?

Ver preregistro-ponte.md. Passos, nesta ordem:
    python ponte.py palavras  ../../dados/gutenberg palavras-ponte.json        # lista de palavras e divisão
    python ponte.py sintetico                                                # validação do método (parte A)
    python ponte.py medir gemma palavras-ponte.json ../../dados/ponte/gemma.npz
    python ponte.py medir qwen  palavras-ponte.json ../../dados/ponte/qwen.npz
    python ponte.py formato  palavras-ponte.json ../../dados/ponte resultado-ponte-formato.json   # parte A
    python ponte.py leitura  palavras-ponte.json ../../dados/ponte resultado-ponte-leitura.json   # parte B
"""
import glob, json, os, sys, time
from collections import Counter
import numpy as np

from subespaco import FRASES
from distancia import texto_livro

SEMENTE = 2026121008
N_BOOT = 2000
NIVEL = 0.99
K = 100                       # dimensões principais em que o giro é feito
N_PALAVRAS, N_AJUSTE = 1000, 500
PULAR_TOPO = 100              # as 100 palavras mais frequentes (quase todas gramaticais) ficam de fora
MIN_OCORR, MIN_LIVROS = 100, 21
FRASES_USADAS = FRASES["en"][:5]
EXEMPLOS = ["apple", "violin"]  # palavras dos exemplos do prompt da parte B; ficam fora da lista
CAMADAS = {6: 6, 13: 14, 20: 22}  # Gemma (26 camadas) → Qwen (28 camadas), mesma profundidade relativa
MODELOS = {"gemma": "google/gemma-2-2b", "qwen": "Qwen/Qwen2.5-1.5B"}
ACASO_A = 0.05                # piso de "muito acima do acaso" na parte A (acaso = 1/500 = 0,002)


def ic(v):
    a = (1 - NIVEL) / 2
    return [round(float(np.quantile(v, a)), 4), round(float(np.quantile(v, 1 - a)), 4)]


# ---------------------------------------------------------------- passo 1: palavras

def palavras(pasta, saida):
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained(MODELOS["qwen"])
    freq, livros_com = Counter(), Counter()
    for caminho in sorted(glob.glob(os.path.join(pasta, "*.txt"))):
        f = Counter(texto_livro(caminho))
        freq.update(f)
        livros_com.update(f.keys())
    cand = [w for w, n in freq.most_common() if n >= MIN_OCORR and livros_com[w] >= MIN_LIVROS
            and len(w) >= 3]
    escolhidas = []
    for w in cand[PULAR_TOPO:]:
        if w in EXEMPLOS:
            continue
        if len(tq(" " + w, add_special_tokens=False).input_ids) == 1:
            escolhidas.append(w)
        if len(escolhidas) == N_PALAVRAS:
            break
    rng = np.random.default_rng(SEMENTE)
    ordem = rng.permutation(N_PALAVRAS)
    ajuste, teste = sorted(ordem[:N_AJUSTE].tolist()), sorted(ordem[N_AJUSTE:].tolist())
    # para cada palavra de teste, 3 distratoras sorteadas entre as outras palavras de teste (parte B)
    distratoras = {i: rng.choice([j for j in teste if j != i], 3, replace=False).tolist() for i in teste}
    json.dump({"palavras": escolhidas, "ajuste": ajuste, "teste": teste,
               "distratoras": {str(i): v for i, v in distratoras.items()}},
              open(saida, "w"), ensure_ascii=False, indent=1)
    print(f"{len(cand)} candidatas; {len(escolhidas)} escolhidas (um token só no Qwen)")
    print("primeiras 30:", escolhidas[:30])
    print("últimas 30:", escolhidas[-30:])


# ---------------------------------------------------------------- análise da parte A

def preparar(X, ajuste):
    """Centra pela média das palavras de ajuste e divide por uma escala global (não deforma)."""
    X = X - X[ajuste].mean(0)
    return X / np.sqrt((X[ajuste] ** 2).sum(1).mean())


def base_pca(X, ajuste, k=None):
    k = K if k is None else k   # lido na hora da chamada, para a varredura exploratória de K funcionar
    _, _, Vt = np.linalg.svd(X[ajuste], full_matrices=False)
    return Vt[:k].T


def giro(A, B):
    """Melhor rotação (ortogonal) que leva A em B."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def linear(A, B, rng):
    """Mapa linear livre (ridge), com λ escolhido por validação cruzada em 5 partes dentro do ajuste."""
    lams = [1e-3, 1e-2, 1e-1, 1, 10]
    partes = np.array_split(rng.permutation(len(A)), 5)
    erro = []
    for lam in lams:
        e = 0
        for p in partes:
            m = np.setdiff1d(np.arange(len(A)), p)
            W = np.linalg.solve(A[m].T @ A[m] + lam * np.eye(A.shape[1]), A[m].T @ B[m])
            e += ((A[p] @ W - B[p]) ** 2).sum()
        erro.append(e)
    lam = lams[int(np.argmin(erro))]
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B), lam


def acertos(P, Y):
    """Para cada linha de P, o vizinho mais próximo (cosseno) entre as linhas de Y é a própria palavra?"""
    Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
    Yn = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return (Pn @ Yn.T).argmax(1) == np.arange(len(P))


def rotulo_A(r):
    aR, g, aL = r["giro"]["ic"], r["g"]["ic"], r["linear"]["ic"]
    if aR[0] > ACASO_A and g[0] >= 0.8:
        return "mesmo formato"
    if aL[0] > ACASO_A and g[1] < 0.7:
        return "formatos diferentes"
    if aL[1] < ACASO_A:
        return "sem relação"
    return "indefinido"


def razao(r2_giro, r2_linear):
    """g = R² do giro / R² da deformação livre; 0 quando nem a deformação livre explica nada (R² < 0,05)."""
    return float(r2_giro / r2_linear) if r2_linear >= 0.05 else 0.0


def analise_A(X, Y, ajuste, teste, rng):
    X, Y = preparar(X, ajuste), preparar(Y, ajuste)
    Xk, Yk = X @ base_pca(X, ajuste), Y @ base_pca(Y, ajuste)
    R = giro(Xk[ajuste], Yk[ajuste])
    R = R * np.trace(Xk[ajuste].T @ Yk[ajuste] @ R.T) / (Xk[ajuste] ** 2).sum()   # escala global: não deforma
    W, lam = linear(Xk[ajuste], Yk[ajuste], rng)
    Rs = giro(Xk[ajuste], Yk[rng.permutation(ajuste)])
    mapas = {"giro": R, "linear": W, "embaralhado": Rs}
    ok = {n: acertos(Xk[teste] @ M, Yk[teste]) for n, M in mapas.items()}
    # quanto da posição das palavras de teste cada mapa explica (R²), palavra a palavra
    tot = (Yk[teste] ** 2).sum(1)
    res = {n: ((Xk[teste] @ M - Yk[teste]) ** 2).sum(1) for n, M in mapas.items() if n != "embaralhado"}
    r2 = lambda n, s: 1 - res[n][s].sum() / tot[s].sum()
    boot = {n: [] for n in ("giro", "linear", "embaralhado", "r2_giro", "r2_linear", "g")}
    n = len(teste)
    todos = np.arange(n)
    for _ in range(N_BOOT):
        s = rng.integers(0, n, n)
        for a in ("giro", "linear", "embaralhado"):
            boot[a].append(ok[a][s].mean())
        boot["r2_giro"].append(r2("giro", s))
        boot["r2_linear"].append(r2("linear", s))
        boot["g"].append(razao(boot["r2_giro"][-1], boot["r2_linear"][-1]))
    r = {a: {"valor": round(float(ok[a].mean()), 4), "ic": ic(boot[a])} for a in ok}
    for a in ("r2_giro", "r2_linear"):
        r[a] = {"valor": round(float(r2(a[3:], todos)), 4), "ic": ic(boot[a])}
    r["g"] = {"valor": round(razao(r2("giro", todos), r2("linear", todos)), 4), "ic": ic(boot["g"])}
    r["lambda"] = lam
    r["rotulo"] = rotulo_A(r)
    return r


def rsa(X, Y, idx, rng, n_perm=1000):
    """Exploratório, sem ajuste: correlação de Spearman entre as distâncias (1 − cos) nos dois modelos."""
    from scipy.stats import spearmanr

    def dist(Z):
        Z = Z[idx] - Z[idx].mean(0)
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        return 1 - Z @ Z.T
    Dx, Dy = dist(X), dist(Y)
    iu = np.triu_indices(len(idx), 1)
    obs = spearmanr(Dx[iu], Dy[iu]).statistic
    nulo = []
    for _ in range(n_perm):
        p = rng.permutation(len(idx))
        nulo.append(spearmanr(Dx[iu], Dy[np.ix_(p, p)][iu]).statistic)
    return {"rho": round(float(obs), 4), "nulo_99": round(float(np.quantile(nulo, 0.99)), 4)}


def apoio(rotulos, alvo, contra):
    return sum(r == alvo for r in rotulos) >= 2 and not any(r == contra for r in rotulos)


# ---------------------------------------------------------------- passo 2: validação (parte A)

def sintetico():
    """Mundos artificiais com o espectro parecido com o de um modelo: lei de potência em 300 dimensões latentes."""
    rng = np.random.default_rng(SEMENTE)
    n, r, dg, dq = N_PALAVRAS, 300, 2304, 1536
    ajuste = sorted(rng.permutation(n)[:N_AJUSTE].tolist())
    teste = sorted(set(range(n)) - set(ajuste))

    def ortho(a, b):
        q, _ = np.linalg.qr(rng.normal(size=(max(a, b), min(a, b))))
        return q if a >= b else q.T

    acertos_tot = total = deformado_como_mesmo = 0
    for mundo in ("mesmo formato", "formatos diferentes", "sem relação", "deformação leve (informativo)"):
        for ruido in (0.3, 0.6, 1.0):
            for rep in range(3):
                Z = rng.normal(size=(n, r)) * (np.arange(1, r + 1) ** -0.6)
                X = Z @ ortho(r, dg) + ruido * 0.05 * rng.normal(size=(n, dg))
                if mundo == "mesmo formato":
                    Zy = Z
                elif mundo == "sem relação":
                    Zy = rng.normal(size=(n, r)) * (np.arange(1, r + 1) ** -0.6)
                else:
                    fator = 30 if mundo == "formatos diferentes" else 3
                    # estica de forma desigual os eixos principais do próprio mapa, depois gira
                    s = np.exp(rng.uniform(-np.log(fator) / 2, np.log(fator) / 2, r))
                    Zy = (Z * s) @ ortho(r, r)
                Y = Zy @ ortho(r, dq) + ruido * 0.05 * rng.normal(size=(n, dq))
                res = analise_A(X, Y, ajuste, teste, rng)
                esperado = {"mesmo formato": "mesmo formato", "formatos diferentes": "formatos diferentes",
                            "sem relação": "sem relação"}.get(mundo)
                if esperado:
                    acertos_tot += res["rotulo"] == esperado
                    total += 1
                    deformado_como_mesmo += mundo == "formatos diferentes" and res["rotulo"] == "mesmo formato"
                if rep == 2:
                    print(f"{mundo:30s} ruído {ruido}: acerto giro={res['giro']['valor']:.3f} linear={res['linear']['valor']:.3f} "
                          f"R² giro={res['r2_giro']['valor']:.2f} linear={res['r2_linear']['valor']:.2f} "
                          f"g={res['g']['valor']:.2f} {res['g']['ic']} embaralhado={res['embaralhado']['valor']:.3f} "
                          f"→ {res['rotulo']} {'' if not esperado else ('ok' if res['rotulo'] == esperado else 'ERRO')}"
                          " (último de 3)", flush=True)
    print(f"\nacertos: {acertos_tot}/{total}   mundos deformados lidos como mesmo formato: {deformado_como_mesmo}")
    print(f"critério (≥90% e nenhum deformado lido como mesmo formato): "
          f"{acertos_tot >= 0.9 * total and deformado_como_mesmo == 0}")


# ---------------------------------------------------------------- passo 3: medir

def medir(nome, arq_palavras, saida):
    import torch
    from transformers import AutoModel, AutoTokenizer
    ws = json.load(open(arq_palavras))["palavras"]
    tok = AutoTokenizer.from_pretrained(MODELOS[nome])
    tok.padding_side = "right"
    mdl = AutoModel.from_pretrained(MODELOS[nome], dtype=torch.float32)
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
    C = out.reshape(nL, len(ws), len(FRASES_USADAS), -1).mean(2)  # camadas × palavras × d
    os.makedirs(os.path.dirname(saida), exist_ok=True)
    np.savez(saida, C=C)
    print(f"{nome}: {nL} camadas, {len(ws)} palavras, {time.time() - t0:.0f}s → {saida}")


# ---------------------------------------------------------------- passo 4: parte A no modelo

def formato(arq_palavras, pasta, saida):
    P = json.load(open(arq_palavras))
    Cg, Cq = np.load(os.path.join(pasta, "gemma.npz"))["C"], np.load(os.path.join(pasta, "qwen.npz"))["C"]
    rng = np.random.default_rng(SEMENTE)
    res = {"principais": [], "exploratorio": {}}
    for Lg, Lq in CAMADAS.items():
        r = analise_A(Cg[Lg].astype(np.float64), Cq[Lq].astype(np.float64), P["ajuste"], P["teste"], rng)
        r.update({"camada_gemma": Lg, "camada_qwen": Lq})
        res["principais"].append(r)
        print(f"Gemma {Lg:2d} → Qwen {Lq:2d}: acerto giro={r['giro']['valor']:.3f} {r['giro']['ic']}  "
              f"linear={r['linear']['valor']:.3f} {r['linear']['ic']}  R² giro={r['r2_giro']['valor']:.3f} "
              f"linear={r['r2_linear']['valor']:.3f}  g={r['g']['valor']:.2f} {r['g']['ic']}  "
              f"embaralhado={r['embaralhado']['valor']:.3f}  → {r['rotulo']}", flush=True)
    rot = [r["rotulo"] for r in res["principais"]]
    res["H8_apoio"] = apoio(rot, "mesmo formato", "formatos diferentes")
    res["H8linha_apoio"] = apoio(rot, "formatos diferentes", "mesmo formato")
    print(f"\napoio a H8 (mesmo formato): {res['H8_apoio']}   apoio a H8' (formatos diferentes): {res['H8linha_apoio']}")

    # exploratório: todas as combinações de profundidade relativa, sem distância (RSA) e K
    print("\nexploratório: giro por camada (profundidade relativa igual)")
    ex = []
    for Lg in range(Cg.shape[0]):
        Lq = round(Lg * (Cq.shape[0] - 1) / (Cg.shape[0] - 1))
        r = analise_A(Cg[Lg].astype(np.float64), Cq[Lq].astype(np.float64), P["ajuste"], P["teste"], rng)
        ex.append({"gemma": Lg, "qwen": Lq, "giro": r["giro"]["valor"], "linear": r["linear"]["valor"],
                   "r2_giro": r["r2_giro"]["valor"], "r2_linear": r["r2_linear"]["valor"], "g": r["g"]["valor"]})
        print(f"  {Lg:2d}→{Lq:2d}: acerto giro={r['giro']['valor']:.3f} linear={r['linear']['valor']:.3f} "
              f"R² giro={r['r2_giro']['valor']:.3f} linear={r['r2_linear']['valor']:.3f} g={r['g']['valor']:.2f}", flush=True)
    res["exploratorio"]["por_camada"] = ex
    res["exploratorio"]["rsa"] = {f"{Lg}->{Lq}": rsa(Cg[Lg].astype(np.float64), Cq[Lq].astype(np.float64), P["teste"], rng)
                                  for Lg, Lq in CAMADAS.items()}
    print("  RSA (sem ajuste):", res["exploratorio"]["rsa"])
    global K
    kk = {}
    for k in (25, 50, 200):
        K, kk[k] = k, {}
        for Lg, Lq in CAMADAS.items():
            r = analise_A(Cg[Lg].astype(np.float64), Cq[Lq].astype(np.float64), P["ajuste"], P["teste"], rng)
            kk[k][f"{Lg}->{Lq}"] = {"giro": r["giro"]["valor"], "linear": r["linear"]["valor"], "g": r["g"]["valor"],
                                     "r2_giro": r["r2_giro"]["valor"], "r2_linear": r["r2_linear"]["valor"]}
    K = 100
    res["exploratorio"]["K"] = kk
    print("  outros K:", kk)
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- passo 5: parte B no modelo

def leitura(arq_palavras, pasta, saida):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = json.load(open(arq_palavras))
    ws, ajuste, teste = P["palavras"], P["ajuste"], P["teste"]
    Cg, Cq = np.load(os.path.join(pasta, "gemma.npz"))["C"], np.load(os.path.join(pasta, "qwen.npz"))["C"]
    tok = AutoTokenizer.from_pretrained(MODELOS["qwen"])
    mdl = AutoModelForCausalLM.from_pretrained(MODELOS["qwen"], dtype=torch.float32)
    mdl.eval()
    Emb = mdl.get_input_embeddings().weight.detach().numpy().astype(np.float64)
    ids = [tok(" " + w, add_special_tokens=False).input_ids[0] for w in ws]
    E = Emb[ids]                                          # embeddings de entrada das 1000 palavras
    mu_E, norma_E = E[ajuste].mean(0), np.linalg.norm(E[ajuste], axis=1).mean()
    Ec = E - mu_E
    Pq = base_pca(Ec, ajuste)                             # base K do espaço de entrada do Qwen
    rng = np.random.default_rng(SEMENTE)

    def para_entrada(Yk):
        """De volta do espaço K para o espaço de entrada do Qwen, com a norma média das palavras (calibração)."""
        V = Yk @ Pq.T * np.linalg.norm(Ec[ajuste], axis=1).mean() / np.linalg.norm(Yk @ Pq.T, axis=1).mean() + mu_E
        return V / np.linalg.norm(V, axis=1, keepdims=True) * norma_E

    def mensagens(X):
        X = preparar(X, ajuste)
        Xk = X @ base_pca(X, ajuste)
        Ek = Ec @ Pq
        R = giro(Xk[ajuste], Ek[ajuste])
        W, _ = linear(Xk[ajuste], Ek[ajuste], rng)
        Rs = giro(Xk[ajuste], Ek[rng.permutation(ajuste)])
        q, _ = np.linalg.qr(rng.normal(size=(K, K)))
        return {"giro": para_entrada(Xk @ R), "linear": para_entrada(Xk @ W),
                "embaralhado": para_entrada(Xk @ Rs), "giro aleatório": para_entrada(Xk @ q)}

    prefixo = tok("Repeat each word.\nWord: apple\nRepeat: apple\nWord: violin\nRepeat: violin\nWord:",
                  add_special_tokens=False).input_ids
    sufixo = tok("\nRepeat:", add_special_tokens=False).input_ids
    base = mdl.get_input_embeddings()(torch.tensor([prefixo + [0] + sufixo]))[0].detach()
    pos = len(prefixo)

    def ler(V):
        """Para cada palavra de teste, injeta V[i] no lugar da palavra e vê se o Qwen escolhe a certa entre 4."""
        ok = []
        for b in range(0, len(teste), 50):
            lote = teste[b:b + 50]
            x = base.repeat(len(lote), 1, 1).clone()
            x[:, pos] = torch.tensor(V[lote], dtype=torch.float32)
            with torch.no_grad():
                lg = mdl(inputs_embeds=x).logits[:, -1]
            for q, i in enumerate(lote):
                cand = [i] + P["distratoras"][str(i)]
                ok.append(int(lg[q, [ids[c] for c in cand]].argmax()) == 0)
        return np.array(ok)

    def resumo(ok):
        b = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(N_BOOT)]
        return {"valor": round(float(ok.mean()), 4), "ic": ic(b)}

    def dif(a, c):
        b = []
        for _ in range(N_BOOT):
            s = rng.integers(0, len(a), len(a))
            b.append(a[s].mean() - c[s].mean())
        return {"valor": round(float(a.mean() - c.mean()), 4), "ic": ic(b)}

    t0 = time.time()
    fixos = {"texto": E, "texto em K": para_entrada(Ec @ Pq), "sem mensagem": np.tile(mu_E, (len(ws), 1))}
    ok_fixos = {n: ler(V) for n, V in fixos.items()}
    res = {"fixos": {n: resumo(o) for n, o in ok_fixos.items()}, "camadas": []}
    print("  ".join(f"{n}={r['valor']:.3f} {r['ic']}" for n, r in res["fixos"].items()), f"({time.time() - t0:.0f}s)", flush=True)
    for Lg, Lq in CAMADAS.items():
        okg = {n: ler(V) for n, V in mensagens(Cg[Lg].astype(np.float64)).items()}
        okq = ler(mensagens(Cq[Lq].astype(np.float64))["giro"])
        linha = {"camada_gemma": Lg, "camada_qwen": Lq, **{n: resumo(o) for n, o in okg.items()},
                 "qwen→qwen (pré-condição)": resumo(okq),
                 "giro − embaralhado": dif(okg["giro"], okg["embaralhado"]),
                 "giro − giro aleatório": dif(okg["giro"], okg["giro aleatório"])}
        linha["le"] = (linha["giro"]["ic"][0] > 0.25 and linha["giro − embaralhado"]["ic"][0] > 0
                       and linha["giro − giro aleatório"]["ic"][0] > 0)
        res["camadas"].append(linha)
        print(f"Gemma {Lg:2d}: " + "  ".join(f"{n}={linha[n]['valor']:.3f} {linha[n]['ic']}" for n in
              ("giro", "linear", "embaralhado", "giro aleatório", "qwen→qwen (pré-condição)")) +
              f"  → lê: {linha['le']}  ({time.time() - t0:.0f}s)", flush=True)
    pre = (res["fixos"]["texto"]["valor"] >= 0.9 and
           sum(c["qwen→qwen (pré-condição)"]["ic"][0] > 0.25 for c in res["camadas"]) >= 2)
    res["precondicao"] = pre
    res["H8b_apoio"] = pre and sum(c["le"] for c in res["camadas"]) >= 2
    print(f"\npré-condição: {pre}   apoio a H8b (o Qwen lê o giro): {res['H8b_apoio'] if pre else 'inconclusivo'}")

    # exploratório: a camada de entrada do Gemma (embeddings) → entrada do Qwen
    ok0 = ler(mensagens(Cg[0].astype(np.float64))["giro"])
    res["exploratorio"] = {"gemma_entrada_giro": resumo(ok0)}
    print("exploratório: Gemma camada 0 → entrada do Qwen, giro =", res["exploratorio"]["gemma_entrada_giro"])
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    passo, args = sys.argv[1], sys.argv[2:]
    {"palavras": palavras, "sintetico": sintetico, "medir": medir, "formato": formato, "leitura": leitura}[passo](*args)
