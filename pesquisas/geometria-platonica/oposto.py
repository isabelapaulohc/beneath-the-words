"""Teste pré-registrado 9: o oposto de grande atravessa? O Qwen lê uma resposta que o Gemma calculou.

Ver preregistro-oposto.md. Reaproveita as representações de palavras do teste 8 (dados/ponte/*.npz).
    python oposto.py itens  palavras-ponte.json itens-oposto.json
    python oposto.py medir gemma itens-oposto.json ../../dados/ponte/oposto-gemma.npz
    python oposto.py medir qwen  itens-oposto.json ../../dados/ponte/oposto-qwen.npz
    python oposto.py leitura itens-oposto.json palavras-ponte.json ../../dados/ponte resultado-oposto.json
"""
import json, os, sys, time
import numpy as np

from distancia import PARES
from ponte import MODELOS, N_BOOT, ic, preparar, base_pca, giro, linear

SEMENTE = 2026121009
CAMADAS = {6: 6, 13: 14, 20: 22}      # Gemma → Qwen, mesma profundidade relativa (como no teste 8)
EXTRA = [("light", "dark"), ("true", "false"), ("good", "bad"), ("old", "young"), ("fast", "slow"),
         ("high", "low"), ("hard", "soft"), ("long", "short"), ("early", "late"), ("full", "empty"),
         ("war", "peace"), ("buy", "sell"), ("win", "lose"), ("push", "pull"), ("laugh", "cry"),
         ("friend", "enemy"), ("north", "south"), ("black", "white"), ("clean", "dirty"), ("happy", "sad"),
         ("right", "wrong"), ("first", "last"), ("top", "bottom"), ("question", "answer"), ("east", "west"),
         ("heaven", "hell"), ("thick", "thin"), ("deep", "shallow"), ("wet", "dry"), ("cheap", "expensive"),
         ("near", "far"), ("remember", "forget"), ("accept", "refuse"), ("lead", "follow"), ("teach", "learn"),
         ("asleep", "awake")]
PROMPT_EMISSOR = "The opposite of hot is cold. The opposite of up is down. The opposite of {} is"
EXEMPLOS = {"hot", "cold", "up", "down", "apple", "violin"}


# ---------------------------------------------------------------- passo 1: itens

def itens(arq_palavras, saida):
    from transformers import AutoTokenizer
    tq, tg = AutoTokenizer.from_pretrained(MODELOS["qwen"]), AutoTokenizer.from_pretrained(MODELOS["gemma"])
    pares = PARES["en"] + EXTRA
    for a, b in pares:
        for w in (a, b):
            assert len(tq(" " + w, add_special_tokens=False).input_ids) == 1, w
            assert len(tg(" " + w, add_special_tokens=False).input_ids) == 1, w
    usadas = {w for p in pares for w in p} | EXEMPLOS
    P = json.load(open(arq_palavras))
    ws = P["palavras"]
    ancoras = [i for i, w in enumerate(ws) if w not in usadas]
    rng = np.random.default_rng(SEMENTE)
    # cada par vira 2 itens: a → b e b → a. Candidatas: resposta, gatilho e 2 distratoras.
    lista = []
    for k, (a, b) in enumerate(pares):
        for gat, resp in ((a, b), (b, a)):
            dis = [ws[i] for i in rng.choice(ancoras, 2, replace=False)]
            lista.append({"par": k, "gatilho": gat, "resposta": resp, "distratoras": dis})
    json.dump({"pares": pares, "ancoras": ancoras, "itens": lista}, open(saida, "w"), ensure_ascii=False, indent=1)
    print(f"{len(pares)} pares, {len(lista)} itens; {len(ancoras)} âncoras (das 1000 do teste 8, sem as palavras dos pares)")


# ---------------------------------------------------------------- passo 2: medir o estado no fim do prompt

def medir(nome, arq_itens, saida):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    I = json.load(open(arq_itens))["itens"]
    tok = AutoTokenizer.from_pretrained(MODELOS[nome])
    tok.padding_side = "left"
    mdl = AutoModelForCausalLM.from_pretrained(MODELOS[nome], dtype=torch.float32)
    mdl.eval()
    textos = [PROMPT_EMISSOR.format(it["gatilho"]) for it in I]
    estados, escolha = [], []
    t0 = time.time()
    for b in range(0, len(textos), 16):
        enc = tok(textos[b:b + 16], return_tensors="pt", padding=True)
        with torch.no_grad():
            out = mdl(**enc, output_hidden_states=True)
        estados.append(torch.stack([h[:, -1] for h in out.hidden_states], 1).numpy())
        for q, it in enumerate(I[b:b + 16]):
            cand = [it["resposta"], it["gatilho"]] + it["distratoras"]
            ids = [tok(" " + w, add_special_tokens=False).input_ids[0] for w in cand]
            escolha.append(int(out.logits[q, -1, ids].argmax()))  # 0 = resposta, 1 = gatilho
    H = np.concatenate(estados, 0).transpose(1, 0, 2)  # camadas × itens × d
    np.savez(saida, H=H, escolha=np.array(escolha))
    acc = np.mean(np.array(escolha) == 0)
    print(f"{nome}: {len(I)} itens, {time.time() - t0:.0f}s; o próprio {nome} escolhe a resposta em {acc:.1%}")


# ---------------------------------------------------------------- passo 3: leitura pelo Qwen

def leitura(arq_itens, arq_palavras, pasta, saida):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    D = json.load(open(arq_itens))
    I, anc = D["itens"], D["ancoras"]
    ws = json.load(open(arq_palavras))["palavras"]
    Cg, Cq = np.load(os.path.join(pasta, "gemma.npz"))["C"], np.load(os.path.join(pasta, "qwen.npz"))["C"]
    og, oq = np.load(os.path.join(pasta, "oposto-gemma.npz")), np.load(os.path.join(pasta, "oposto-qwen.npz"))
    tok = AutoTokenizer.from_pretrained(MODELOS["qwen"])
    mdl = AutoModelForCausalLM.from_pretrained(MODELOS["qwen"], dtype=torch.float32)
    mdl.eval()
    Emb = mdl.get_input_embeddings().weight.detach().numpy().astype(np.float64)
    tid = lambda w: tok(" " + w, add_special_tokens=False).input_ids[0]
    E = Emb[[tid(w) for w in ws]][anc]                    # embeddings das âncoras
    mu_E, norma_E = E.mean(0), np.linalg.norm(E, axis=1).mean()
    Ec = E - mu_E
    todas = list(range(len(anc)))
    Pq = base_pca(Ec, todas)
    Ek = Ec @ Pq
    rng = np.random.default_rng(SEMENTE)

    def para_entrada(Yk):
        V = Yk @ Pq.T * np.linalg.norm(Ec, axis=1).mean() / np.linalg.norm(Yk @ Pq.T, axis=1).mean() + mu_E
        return V / np.linalg.norm(V, axis=1, keepdims=True) * norma_E

    def mensagens(C_anc, H_itens):
        """Encaixes aprendidos só nas âncoras (palavras), aplicados aos estados no fim do prompt."""
        n = len(anc)
        # o fim do prompt tem um componente comum a todos os itens, que as âncoras (palavras) não têm:
        # troca-se a média dos itens pela média das âncoras antes do encaixe
        H_itens = H_itens - H_itens.mean(0) + C_anc.mean(0)
        X = preparar(np.vstack([C_anc, H_itens]), list(range(n)))
        Xk = X @ base_pca(X, list(range(n)))
        R = giro(Xk[:n], Ek)
        W, _ = linear(Xk[:n], Ek, rng)
        Rs = giro(Xk[:n], Ek[rng.permutation(n)])
        q, _ = np.linalg.qr(rng.normal(size=(R.shape[0], R.shape[0])))
        return {"giro": para_entrada(Xk[n:] @ R), "deformação livre": para_entrada(Xk[n:] @ W),
                "embaralhado": para_entrada(Xk[n:] @ Rs), "giro aleatório": para_entrada(Xk[n:] @ q)}

    prefixo = tok("Repeat each word.\nWord: apple\nRepeat: apple\nWord: violin\nRepeat: violin\nWord:",
                  add_special_tokens=False).input_ids
    sufixo = tok("\nRepeat:", add_special_tokens=False).input_ids
    base = mdl.get_input_embeddings()(torch.tensor([prefixo + [0] + sufixo]))[0].detach()
    pos = len(prefixo)
    cand_ids = [[tid(w) for w in [it["resposta"], it["gatilho"]] + it["distratoras"]] for it in I]

    def ler(V):
        """Para cada item, o que o Qwen escolhe: 0 = resposta, 1 = gatilho, 2 ou 3 = distratora."""
        x = base.repeat(len(I), 1, 1).clone()
        x[:, pos] = torch.tensor(V, dtype=torch.float32)
        with torch.no_grad():
            lg = mdl(inputs_embeds=x).logits[:, -1]
        return np.array([int(lg[q, c].argmax()) for q, c in enumerate(cand_ids)])

    # itens válidos: o próprio Gemma escolhe a resposta (há algo calculado para mandar)
    validos = np.where(og["escolha"] == 0)[0]
    pares_validos = sorted({I[i]["par"] for i in validos})
    por_par = {p: [i for i in validos if I[i]["par"] == p] for p in pares_validos}

    def boot(f):
        b = []
        for _ in range(N_BOOT):
            s = rng.choice(pares_validos, len(pares_validos))
            idx = np.concatenate([por_par[p] for p in s])
            b.append(f(idx))
        return ic(b)

    def resumo(esc):
        r = {}
        for nome, v in (("resposta", 0), ("gatilho", 1)):
            f = lambda idx, v=v: float(np.mean(esc[idx] == v))
            r[nome] = {"valor": round(f(validos), 4), "ic": boot(f)}
        f = lambda idx: float(np.mean(esc[idx] == 0) - np.mean(esc[idx] == 1))
        r["resposta − gatilho"] = {"valor": round(f(validos), 4), "ic": boot(f)}
        if r["resposta"]["ic"][0] > 0.25 and r["resposta − gatilho"]["ic"][0] > 0:
            r["rotulo"] = "carrega a resposta"
        elif r["gatilho"]["ic"][0] > 0.25 and r["resposta − gatilho"]["ic"][1] < 0:
            r["rotulo"] = "carrega o gatilho"
        else:
            r["rotulo"] = "indefinido"
        return r

    def dif_resposta(a, c):
        f = lambda idx: float(np.mean(a[idx] == 0) - np.mean(c[idx] == 0))
        return {"valor": round(f(validos), 4), "ic": boot(f)}

    t0 = time.time()
    res = {"gemma_acerta": round(float(np.mean(og["escolha"] == 0)), 4),
           "qwen_acerta": round(float(np.mean(oq["escolha"] == 0)), 4),
           "itens_validos": int(len(validos)), "pares_validos": len(pares_validos), "camadas": []}
    print(f"o Gemma escolhe a resposta em {res['gemma_acerta']:.1%} dos {len(I)} itens; "
          f"o Qwen, em {res['qwen_acerta']:.1%}. Itens válidos: {len(validos)} ({len(pares_validos)} pares)")
    esc_por_camada = {}
    for Lg, Lq in CAMADAS.items():
        Mg = mensagens(Cg[Lg][anc].astype(np.float64), og["H"][Lg].astype(np.float64))
        esc = {n: ler(V) for n, V in Mg.items()}
        esc["qwen→qwen"] = ler(mensagens(Cq[Lq][anc].astype(np.float64), oq["H"][Lq].astype(np.float64))["giro"])
        esc_por_camada[Lg] = esc
        linha = {"camada_gemma": Lg, "camada_qwen": Lq, **{n: resumo(e) for n, e in esc.items()},
                 "giro − embaralhado (resposta)": dif_resposta(esc["giro"], esc["embaralhado"]),
                 "giro − giro aleatório (resposta)": dif_resposta(esc["giro"], esc["giro aleatório"])}
        linha["controles_ok"] = (linha["giro − embaralhado (resposta)"]["ic"][0] > 0 and
                                 linha["giro − giro aleatório (resposta)"]["ic"][0] > 0)
        res["camadas"].append(linha)
        g = linha["giro"]
        print(f"Gemma {Lg:2d}: giro resposta={g['resposta']['valor']:.3f} {g['resposta']['ic']} "
              f"gatilho={g['gatilho']['valor']:.3f} {g['gatilho']['ic']} → {g['rotulo']}  | "
              + "  ".join(f"{n}: r={linha[n]['resposta']['valor']:.2f} g={linha[n]['gatilho']['valor']:.2f}"
                          for n in ("deformação livre", "embaralhado", "giro aleatório", "qwen→qwen"))
              + f"  | qwen→qwen: {linha['qwen→qwen']['rotulo']}  controles ok: {linha['controles_ok']}  ({time.time() - t0:.0f}s)",
              flush=True)
    c20 = res["camadas"][-1]
    pre = res["gemma_acerta"] >= 0.8 and c20["qwen→qwen"]["rotulo"] == "carrega a resposta"
    res["precondicao"] = pre
    res["H9_apoio"] = pre and c20["giro"]["rotulo"] == "carrega a resposta" and c20["controles_ok"]
    res["H9linha_apoio"] = pre and c20["giro"]["rotulo"] == "carrega o gatilho"
    d = dif_resposta(esc_por_camada[20]["giro"], esc_por_camada[6]["giro"])
    res["H9a"] = {"resposta_20_menos_6": d, "apoio": d["ic"][0] > 0}
    print(f"\npré-condição: {pre}   H9 (a resposta atravessa): {res['H9_apoio'] if pre else 'inconclusivo'}   "
          f"H9' (só o gatilho): {res['H9linha_apoio'] if pre else 'inconclusivo'}   "
          f"H9a (resposta cresce de 6 para 20): {res['H9a']['apoio']} {d}")

    # exploratório: todas as camadas do Gemma, só o giro
    nq = Cq.shape[0]
    ex = []
    for Lg in range(Cg.shape[0]):
        e = ler(mensagens(Cg[Lg][anc].astype(np.float64), og["H"][Lg].astype(np.float64))["giro"])
        Lq = round(Lg * (nq - 1) / (Cg.shape[0] - 1))
        eq = ler(mensagens(Cq[Lq][anc].astype(np.float64), oq["H"][Lq].astype(np.float64))["giro"])
        ex.append({"gemma": Lg, "resposta": round(float(np.mean(e[validos] == 0)), 3),
                   "gatilho": round(float(np.mean(e[validos] == 1)), 3),
                   "qwen": Lq, "qwen_resposta": round(float(np.mean(eq[validos] == 0)), 3),
                   "qwen_gatilho": round(float(np.mean(eq[validos] == 1)), 3)})
        print(f"  {Lg:2d}: resposta={ex[-1]['resposta']:.2f} gatilho={ex[-1]['gatilho']:.2f}   "
              f"(qwen→qwen {Lq:2d}: resposta={ex[-1]['qwen_resposta']:.2f} gatilho={ex[-1]['qwen_gatilho']:.2f})", flush=True)
    res["exploratorio_por_camada"] = ex
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    passo, args = sys.argv[1], sys.argv[2:]
    {"itens": itens, "medir": medir, "leitura": leitura}[passo](*args)
