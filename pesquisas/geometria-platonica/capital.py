"""Teste pré-registrado 11: país → capital. Uma resposta longe do gatilho atravessa do Gemma para o Qwen?

Ver preregistro-capital.md. Usa as palavras-âncora do teste 8 (dados/ponte/gemma.npz, qwen.npz).
    python capital.py itens  palavras-ponte.json itens-capital.json
    python capital.py medir gemma itens-capital.json ../../dados/ponte/capital-gemma.npz
    python capital.py medir qwen  itens-capital.json ../../dados/ponte/capital-qwen.npz
    python capital.py leitura itens-capital.json ../../dados/ponte resultado-capital.json
"""
import json, os, sys, time
import numpy as np

from ponte import MODELOS, N_BOOT, K, ic, preparar, base_pca, giro, linear

SEMENTE = 2026121011
PARES = [("France", "Paris"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Germany", "Berlin"), ("England", "London"),
         ("Russia", "Moscow"), ("China", "Beijing"), ("India", "Delhi"), ("Greece", "Athens"), ("Portugal", "Lisbon"),
         ("Austria", "Vienna"), ("Ireland", "Dublin"), ("Norway", "Oslo"), ("Sweden", "Stockholm"),
         ("Denmark", "Copenhagen"), ("Finland", "Helsinki"), ("Poland", "Warsaw"), ("Hungary", "Budapest"),
         ("Belgium", "Brussels"), ("Netherlands", "Amsterdam"), ("Switzerland", "Bern"), ("Turkey", "Ankara"),
         ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Syria", "Damascus"), ("Lebanon", "Beirut"), ("Kenya", "Nairobi"),
         ("Peru", "Lima"), ("Chile", "Santiago"), ("Cuba", "Havana"), ("Canada", "Ottawa"), ("Australia", "Canberra"),
         ("Thailand", "Bangkok"), ("Indonesia", "Jakarta"), ("Philippines", "Manila"), ("Pakistan", "Islamabad"),
         ("Afghanistan", "Kabul"), ("Bulgaria", "Sofia"), ("Scotland", "Edinburgh"), ("Wales", "Cardiff"),
         ("Taiwan", "Taipei"), ("Jamaica", "Kingston")]
EXEMPLOS = {"Japan", "Tokyo", "Egypt", "Cairo", "apple", "violin"}
PROMPTS = {"país→capital": "The capital of Japan is Tokyo. The capital of Egypt is Cairo. The capital of {} is",
           "capital→país": "Tokyo is the capital of Japan. Cairo is the capital of Egypt. {} is the capital of"}
FONTE_G, FONTE_Q = 20, 22
ALVOS = [4, 8, 14]
PROMPT_RECEPTOR = "Repeat each word.\nWord: apple\nRepeat: apple\nWord: violin\nRepeat: violin\nWord: x\nRepeat:"
GRADE_FONTES_G = [6, 13, 16, 20, 23]
GRADE_ALVOS = [2, 4, 8, 14, 22]


# ---------------------------------------------------------------- passo 1: itens

def itens(arq_palavras, saida):
    from transformers import AutoTokenizer
    tq, tg = AutoTokenizer.from_pretrained(MODELOS["qwen"]), AutoTokenizer.from_pretrained(MODELOS["gemma"])
    for p in PARES:
        for w in p:
            assert len(tq(" " + w, add_special_tokens=False).input_ids) == 1, w
            assert len(tg(" " + w, add_special_tokens=False).input_ids) == 1, w
    usadas = {w.lower() for p in PARES for w in p} | {w.lower() for w in EXEMPLOS}
    ws = json.load(open(arq_palavras))["palavras"]
    ancoras = [i for i, w in enumerate(ws) if w not in usadas]
    rng = np.random.default_rng(SEMENTE)
    lista = []
    for k, (pais, cap) in enumerate(PARES):
        outros = [j for j in range(len(PARES)) if j != k]
        for sentido, gat, resp, t_resp, t_gat in (("país→capital", pais, cap, 1, 0), ("capital→país", cap, pais, 0, 1)):
            a, b = rng.choice(outros, 2, replace=False)
            # distratoras: uma do tipo da resposta e uma do tipo do gatilho, de outros pares
            lista.append({"par": k, "sentido": sentido, "gatilho": gat, "resposta": resp,
                          "distratoras": [PARES[a][t_resp], PARES[b][t_gat]]})
    json.dump({"pares": PARES, "ancoras": ancoras, "itens": lista}, open(saida, "w"), ensure_ascii=False, indent=1)
    print(f"{len(PARES)} pares, {len(lista)} itens; {len(ancoras)} âncoras "
          f"({len(ws) - len(ancoras)} palavras da lista do teste 8 coincidem com países, capitais ou exemplos e saem)")


# ---------------------------------------------------------------- passo 2: medir

def medir(nome, arq_itens, saida):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    I = json.load(open(arq_itens))["itens"]
    tok = AutoTokenizer.from_pretrained(MODELOS[nome])
    tok.padding_side = "left"
    mdl = AutoModelForCausalLM.from_pretrained(MODELOS[nome], dtype=torch.float32)
    mdl.eval()
    textos = [PROMPTS[it["sentido"]].format(it["gatilho"]) for it in I]
    estados, escolha = [], []
    t0 = time.time()
    for b in range(0, len(textos), 16):
        enc = tok(textos[b:b + 16], return_tensors="pt", padding=True)
        with torch.no_grad():
            out = mdl(**enc, output_hidden_states=True)
        estados.append(torch.stack([h[:, -1] for h in out.hidden_states], 1).numpy())
        for q, it in enumerate(I[b:b + 16]):
            ids = [tok(" " + w, add_special_tokens=False).input_ids[0] for w in [it["resposta"], it["gatilho"]] + it["distratoras"]]
            escolha.append(int(out.logits[q, -1, ids].argmax()))
    H = np.concatenate(estados, 0).transpose(1, 0, 2)
    np.savez(saida, H=H, escolha=np.array(escolha))
    print(f"{nome}: {len(I)} itens, {time.time() - t0:.0f}s; o próprio {nome} escolhe a resposta em "
          f"{np.mean(np.array(escolha) == 0):.1%}")


# ---------------------------------------------------------------- passo 3: leitura pelo meio do Qwen

def leitura(arq_itens, pasta, saida):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    D = json.load(open(arq_itens))
    I, anc = D["itens"], D["ancoras"]
    Cg, Cq = np.load(os.path.join(pasta, "gemma.npz"))["C"], np.load(os.path.join(pasta, "qwen.npz"))["C"]
    og, oq = np.load(os.path.join(pasta, "capital-gemma.npz")), np.load(os.path.join(pasta, "capital-qwen.npz"))
    tok = AutoTokenizer.from_pretrained(MODELOS["qwen"])
    mdl = AutoModelForCausalLM.from_pretrained(MODELOS["qwen"], dtype=torch.float32)
    mdl.eval()
    rng = np.random.default_rng(SEMENTE)
    tid = lambda w: tok(" " + w, add_special_tokens=False).input_ids[0]
    cand_ids = [[tid(w) for w in [it["resposta"], it["gatilho"]] + it["distratoras"]] for it in I]
    enc = tok(PROMPT_RECEPTOR, return_tensors="pt", add_special_tokens=False)
    pos = enc.input_ids[0].tolist().index(tok(" x", add_special_tokens=False).input_ids[0])
    n = len(anc)
    grupos = {s: [i for i, it in enumerate(I) if it["sentido"] == s] for s in PROMPTS}

    def recentrar(H, C_anc):
        """Troca a média dos itens de cada sentido (o componente comum de cada prompt) pela média das âncoras."""
        H = H.copy()
        for idx in grupos.values():
            H[idx] = H[idx] - H[idx].mean(0) + C_anc.mean(0)
        return H

    def ler(V, alvo):
        assert np.all(np.isfinite(V)) and np.all(np.linalg.norm(V, axis=1) > 0), "mensagem inválida"
        Vt = torch.tensor(V, dtype=torch.float32)

        def gancho(mod, ent, sai):
            sai = sai.clone()
            sai[:, pos] = Vt
            return sai
        h = mdl.model.layers[alvo - 1].register_forward_hook(gancho)
        try:
            with torch.no_grad():
                lg = mdl(input_ids=enc.input_ids.repeat(len(V), 1)).logits[:, -1]
        finally:
            h.remove()
        return np.array([int(lg[q, c].argmax()) for q, c in enumerate(cand_ids)])

    def ao_alvo(Yk, Pq, alvo):
        Qa = Cq[alvo][anc].astype(np.float64)
        mu, Qc = Qa.mean(0), Qa - Qa.mean(0)
        V = Yk @ Pq.T * np.sqrt((Qc ** 2).sum(1).mean()) + mu
        return V / np.linalg.norm(V, axis=1, keepdims=True) * np.linalg.norm(Qa, axis=1).mean()

    def encaixes(Xa, Hit, alvo):
        X = preparar(np.vstack([Xa, recentrar(Hit, Xa)]), list(range(n)))
        Xk = X @ base_pca(X, list(range(n)))
        Y = preparar(Cq[alvo][anc].astype(np.float64), list(range(n)))
        Pq = base_pca(Y, list(range(n)))
        Yk = Y @ Pq
        R = giro(Xk[:n], Yk)
        R = R * np.trace(Xk[:n].T @ Yk @ R.T) / (Xk[:n] ** 2).sum()
        return Xk, Yk, Pq, R

    def mensagens(fonte_g, alvo):
        Xk, Yk, Pq, R = encaixes(Cg[fonte_g][anc].astype(np.float64), og["H"][fonte_g].astype(np.float64), alvo)
        W, _ = linear(Xk[:n], Yk, rng)
        Rs = giro(Xk[:n], Yk[rng.permutation(n)])
        q, _ = np.linalg.qr(rng.normal(size=(K, K)))
        return {"giro": ao_alvo(Xk[n:] @ R, Pq, alvo), "deformação livre": ao_alvo(Xk[n:] @ W, Pq, alvo),
                "embaralhado": ao_alvo(Xk[n:] @ Rs, Pq, alvo), "giro aleatório": ao_alvo(Xk[n:] @ q, Pq, alvo)}

    def proprias(alvo):
        Qa_f = Cq[FONTE_Q][anc].astype(np.float64)
        Xk, Yk, Pq, R = encaixes(Qa_f, oq["H"][FONTE_Q].astype(np.float64), alvo)
        Hq = recentrar(oq["H"][FONTE_Q].astype(np.float64), Qa_f)
        Qa = Cq[alvo][anc].astype(np.float64)
        return {"qwen em K": ao_alvo(Xk[n:] @ R, Pq, alvo),
                "qwen recentrado": Hq / np.linalg.norm(Hq, axis=1, keepdims=True) * np.linalg.norm(Qa, axis=1).mean()}

    validos = np.where(og["escolha"] == 0)[0]
    pares_validos = sorted({I[i]["par"] for i in validos})
    por_par = {p: [i for i in validos if I[i]["par"] == p] for p in pares_validos}

    def boot(f):
        b = []
        for _ in range(N_BOOT):
            s = rng.choice(pares_validos, len(pares_validos))
            b.append(f(np.concatenate([por_par[p] for p in s])))
        return ic(b)

    def resumo(esc):
        r = {}
        for nome, v in (("resposta", 0), ("gatilho", 1), ("mesmo tipo da resposta", 2)):
            f = lambda idx, v=v: float(np.mean(esc[idx] == v))
            r[nome] = {"valor": round(f(validos), 4), "ic": boot(f)}
        f = lambda idx: float(np.mean(esc[idx] == 0) - np.mean(esc[idx] == 1))
        r["resposta − gatilho"] = {"valor": round(f(validos), 4), "ic": boot(f)}
        f = lambda idx: float(np.mean(esc[idx] == 0) - np.mean(esc[idx] == 2))
        r["resposta − mesmo tipo"] = {"valor": round(f(validos), 4), "ic": boot(f)}
        if (r["resposta"]["ic"][0] > 0.25 and r["resposta − gatilho"]["ic"][0] > 0
                and r["resposta − mesmo tipo"]["ic"][0] > 0):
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
           "itens_validos": int(len(validos)), "pares_validos": len(pares_validos), "alvos": []}
    print(f"o Gemma escolhe a resposta em {res['gemma_acerta']:.1%} dos {len(I)} itens; o Qwen, em "
          f"{res['qwen_acerta']:.1%}. Itens válidos: {len(validos)} ({len(pares_validos)} pares)", flush=True)
    sem = ler(np.tile(Cq[ALVOS[0]][anc].mean(0), (len(I), 1)), ALVOS[0])
    res["sem_mensagem_alvo4"] = resumo(sem)
    for alvo in ALVOS:
        esc = {nm: ler(V, alvo) for nm, V in mensagens(FONTE_G, alvo).items()}
        esc.update({nm: ler(V, alvo) for nm, V in proprias(alvo).items()})
        linha = {"alvo": alvo, **{nm: resumo(e) for nm, e in esc.items()},
                 "giro − embaralhado (resposta)": dif_resposta(esc["giro"], esc["embaralhado"]),
                 "giro − giro aleatório (resposta)": dif_resposta(esc["giro"], esc["giro aleatório"]),
                 "giro − qwen em K (resposta)": dif_resposta(esc["giro"], esc["qwen em K"])}
        linha["controles_ok"] = (linha["giro − embaralhado (resposta)"]["ic"][0] > 0 and
                                 linha["giro − giro aleatório (resposta)"]["ic"][0] > 0)
        linha["por_sentido_giro"] = {s: round(float(np.mean(esc["giro"][[i for i in validos if i in idx]] == 0)), 3)
                                     for s, idx in grupos.items()}
        res["alvos"].append(linha)
        print(f"alvo {alvo:2d}: " + "  ".join(
            f"{nm}: r={linha[nm]['resposta']['valor']:.2f} g={linha[nm]['gatilho']['valor']:.2f} "
            f"t={linha[nm]['mesmo tipo da resposta']['valor']:.2f} ({linha[nm]['rotulo']})"
            for nm in ("giro", "qwen recentrado", "qwen em K", "deformação livre", "embaralhado", "giro aleatório"))
            + f"  controles ok: {linha['controles_ok']}  ({time.time() - t0:.0f}s)", flush=True)

    cand = [l for l in res["alvos"] if l["qwen recentrado"]["rotulo"] == "carrega a resposta"]
    res["precondicao"] = bool(cand)
    if cand:
        princ = max(cand, key=lambda l: l["qwen recentrado"]["resposta − gatilho"]["valor"])
        res["alvo_principal"] = princ["alvo"]
        res["H11_apoio"] = princ["giro"]["rotulo"] == "carrega a resposta" and princ["controles_ok"]
        res["H11linha_apoio"] = princ["giro"]["rotulo"] == "carrega o gatilho"
        print(f"\npré-condição: True (alvo principal: {princ['alvo']})   H11 (a resposta atravessa): {res['H11_apoio']}   "
              f"H11' (só o gatilho): {res['H11linha_apoio']}")
    else:
        print("\npré-condição: False → H11 e H11' inconclusivos")
    print("sem mensagem (alvo 4):", {k: res["sem_mensagem_alvo4"][k]["valor"] for k in ("resposta", "gatilho", "mesmo tipo da resposta")})

    grade = {}
    for fg in GRADE_FONTES_G:
        for alvo in GRADE_ALVOS:
            e = ler(mensagens(fg, alvo)["giro"], alvo)
            grade[f"{fg}->{alvo}"] = {"resposta": round(float(np.mean(e[validos] == 0)), 3),
                                      "gatilho": round(float(np.mean(e[validos] == 1)), 3),
                                      "mesmo tipo": round(float(np.mean(e[validos] == 2)), 3)}
        print(f"  Gemma {fg:2d} → alvos {GRADE_ALVOS}: " + "  ".join(
            f"r={grade[f'{fg}->{a}']['resposta']:.2f}/g={grade[f'{fg}->{a}']['gatilho']:.2f}" for a in GRADE_ALVOS), flush=True)
    res["exploratorio_grade"] = grade
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    passo, args = sys.argv[1], sys.argv[2:]
    {"itens": itens, "medir": medir, "leitura": leitura}[passo](*args)
