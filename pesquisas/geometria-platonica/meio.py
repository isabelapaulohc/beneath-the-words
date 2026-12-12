"""Teste pré-registrado 10: o oposto de grande atravessa quando o Qwen lê pelo meio?

Ver preregistro-meio.md. Não mede nada novo nos emissores: usa os estados do teste 9 (oposto-*.npz)
e as palavras-âncora do teste 8 (gemma.npz, qwen.npz).
    python meio.py leitura itens-oposto.json ../../dados/ponte resultado-meio.json
"""
import json, os, sys, time
import numpy as np

from ponte import MODELOS, N_BOOT, K, ic, preparar, base_pca, giro, linear

SEMENTE = 2026121010
FONTE_G, FONTE_Q = 20, 22                 # camada de onde sai o pensamento (a mesma do teste 9)
ALVOS = [4, 8, 14]                        # camadas do Qwen onde o pensamento é injetado
PROMPT_RECEPTOR = "Repeat each word.\nWord: apple\nRepeat: apple\nWord: violin\nRepeat: violin\nWord: x\nRepeat:"
GRADE_FONTES_G = [6, 13, 16, 20, 23]      # exploratório
GRADE_ALVOS = [2, 4, 8, 14, 22]


def carregar(pasta):
    g = np.load(os.path.join(pasta, "gemma.npz"))["C"]
    q = np.load(os.path.join(pasta, "qwen.npz"))["C"]
    og, oq = np.load(os.path.join(pasta, "oposto-gemma.npz")), np.load(os.path.join(pasta, "oposto-qwen.npz"))
    return g, q, og, oq


def recentrar(H, C_anc):
    """Troca a média dos itens (o componente comum "fim de prompt") pela média das âncoras (como no teste 9)."""
    return H - H.mean(0) + C_anc.mean(0)


def leitura(arq_itens, pasta, saida):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    D = json.load(open(arq_itens))
    I, anc = D["itens"], D["ancoras"]
    Cg, Cq, og, oq = carregar(pasta)
    tok = AutoTokenizer.from_pretrained(MODELOS["qwen"])
    mdl = AutoModelForCausalLM.from_pretrained(MODELOS["qwen"], dtype=torch.float32)
    mdl.eval()
    rng = np.random.default_rng(SEMENTE)
    tid = lambda w: tok(" " + w, add_special_tokens=False).input_ids[0]
    cand_ids = [[tid(w) for w in [it["resposta"], it["gatilho"]] + it["distratoras"]] for it in I]
    enc = tok(PROMPT_RECEPTOR, return_tensors="pt", add_special_tokens=False)
    pos = enc.input_ids[0].tolist().index(tok(" x", add_special_tokens=False).input_ids[0])
    n = len(anc)

    def ler(V, alvo):
        """Injeta V[i] na posição de "x", na saída da camada `alvo` do Qwen, e vê qual candidata ele escolhe."""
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

    def ao_alvo(Yk, Q_anc_prep_base, alvo):
        """Das K coordenadas no mapa do Qwen (camada alvo) de volta ao fluxo residual, com a norma média das âncoras."""
        Qa = Cq[alvo][anc].astype(np.float64)
        mu, Qc = Qa.mean(0), Qa - Qa.mean(0)
        esc = np.sqrt((Qc ** 2).sum(1).mean())
        V = Yk @ Q_anc_prep_base.T * esc + mu
        return V / np.linalg.norm(V, axis=1, keepdims=True) * np.linalg.norm(Qa, axis=1).mean()

    def mensagens(fonte_g, alvo):
        """Gemma (camada fonte_g, fim do prompt) → mapa do Qwen na camada alvo, encaixe aprendido nas âncoras."""
        Xa = Cg[fonte_g][anc].astype(np.float64)
        X = preparar(np.vstack([Xa, recentrar(og["H"][fonte_g].astype(np.float64), Xa)]), list(range(n)))
        Xk = X @ base_pca(X, list(range(n)))
        Y = preparar(Cq[alvo][anc].astype(np.float64), list(range(n)))
        Pq = base_pca(Y, list(range(n)))
        Yk = Y @ Pq
        R = giro(Xk[:n], Yk)
        R = R * np.trace(Xk[:n].T @ Yk @ R.T) / (Xk[:n] ** 2).sum()
        W, _ = linear(Xk[:n], Yk, rng)
        Rs = giro(Xk[:n], Yk[rng.permutation(n)])
        q, _ = np.linalg.qr(rng.normal(size=(K, K)))
        return {"giro": ao_alvo(Xk[n:] @ R, Pq, alvo), "deformação livre": ao_alvo(Xk[n:] @ W, Pq, alvo),
                "embaralhado": ao_alvo(Xk[n:] @ Rs, Pq, alvo), "giro aleatório": ao_alvo(Xk[n:] @ q, Pq, alvo)}

    def proprias(alvo):
        """O próprio Qwen: estado da camada FONTE_Q no fim do prompt, levado à camada alvo.
        'qwen recentrado' só troca a média; 'qwen em K' passa pelo mesmo caminho de K direções que o Gemma."""
        Qa_f = Cq[FONTE_Q][anc].astype(np.float64)
        Hq = recentrar(oq["H"][FONTE_Q].astype(np.float64), Qa_f)
        Qa = Cq[alvo][anc].astype(np.float64)
        X = preparar(np.vstack([Qa_f, Hq]), list(range(n)))
        Xk = X @ base_pca(X, list(range(n)))
        Y = preparar(Qa, list(range(n)))
        Pq = base_pca(Y, list(range(n)))
        Yk = Y @ Pq
        R = giro(Xk[:n], Yk)
        R = R * np.trace(Xk[:n].T @ Yk @ R.T) / (Xk[:n] ** 2).sum()
        r = {"qwen em K": ao_alvo(Xk[n:] @ R, Pq, alvo)}
        # 'qwen recentrado': sem K e sem giro; o estado da camada 22 entra como está, com a norma da camada alvo
        r["qwen recentrado"] = Hq / np.linalg.norm(Hq, axis=1, keepdims=True) * np.linalg.norm(Qa, axis=1).mean()
        return r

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
    sem = ler(np.tile(Cq[ALVOS[0]][anc].mean(0), (len(I), 1)), ALVOS[0])
    res = {"itens_validos": int(len(validos)), "sem_mensagem_alvo4": resumo(sem), "alvos": []}
    for alvo in ALVOS:
        esc = {nm: ler(V, alvo) for nm, V in mensagens(FONTE_G, alvo).items()}
        esc.update({nm: ler(V, alvo) for nm, V in proprias(alvo).items()})
        linha = {"alvo": alvo, **{nm: resumo(e) for nm, e in esc.items()},
                 "giro − embaralhado (resposta)": dif_resposta(esc["giro"], esc["embaralhado"]),
                 "giro − giro aleatório (resposta)": dif_resposta(esc["giro"], esc["giro aleatório"]),
                 "giro − qwen em K (resposta)": dif_resposta(esc["giro"], esc["qwen em K"])}
        linha["controles_ok"] = (linha["giro − embaralhado (resposta)"]["ic"][0] > 0 and
                                 linha["giro − giro aleatório (resposta)"]["ic"][0] > 0)
        res["alvos"].append(linha)
        print(f"alvo {alvo:2d}: " + "  ".join(
            f"{nm}: r={linha[nm]['resposta']['valor']:.2f} g={linha[nm]['gatilho']['valor']:.2f} ({linha[nm]['rotulo']})"
            for nm in ("giro", "qwen recentrado", "qwen em K", "deformação livre", "embaralhado", "giro aleatório"))
            + f"  controles ok: {linha['controles_ok']}  ({time.time() - t0:.0f}s)", flush=True)

    # camada principal: escolhida só pelo próprio Qwen (maior resposta − gatilho em 'qwen recentrado')
    cand = [l for l in res["alvos"] if l["qwen recentrado"]["rotulo"] == "carrega a resposta"]
    pre = bool(cand)
    res["precondicao"] = pre
    if pre:
        princ = max(cand, key=lambda l: l["qwen recentrado"]["resposta − gatilho"]["valor"])
        res["alvo_principal"] = princ["alvo"]
        res["H10_apoio"] = princ["giro"]["rotulo"] == "carrega a resposta" and princ["controles_ok"]
        res["H10linha_apoio"] = princ["giro"]["rotulo"] == "carrega o gatilho"
        print(f"\npré-condição: True (alvo principal: {princ['alvo']})   H10 (a resposta atravessa): {res['H10_apoio']}   "
              f"H10' (só o gatilho): {res['H10linha_apoio']}")
    else:
        print("\npré-condição: False → H10 e H10' inconclusivos")
    print("sem mensagem (alvo 4):", res["sem_mensagem_alvo4"]["resposta"], res["sem_mensagem_alvo4"]["gatilho"])

    # exploratório: grade de camadas de origem (Gemma) × camadas de destino (Qwen), só o giro
    grade = {}
    for fg in GRADE_FONTES_G:
        for alvo in GRADE_ALVOS:
            e = ler(mensagens(fg, alvo)["giro"], alvo)
            grade[f"{fg}->{alvo}"] = {"resposta": round(float(np.mean(e[validos] == 0)), 3),
                                      "gatilho": round(float(np.mean(e[validos] == 1)), 3)}
        print(f"  Gemma {fg:2d} → alvos {GRADE_ALVOS}: " +
              "  ".join(f"r={grade[f'{fg}->{a}']['resposta']:.2f}/g={grade[f'{fg}->{a}']['gatilho']:.2f}" for a in GRADE_ALVOS),
              flush=True)
    res["exploratorio_grade"] = grade
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    passo, args = sys.argv[1], sys.argv[2:]
    {"leitura": leitura}[passo](*args)
