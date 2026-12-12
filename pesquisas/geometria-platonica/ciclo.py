"""Teste pré-registrado 3: o Gemma 2 2B fecha o ciclo da vida? (ciclo × linha)

Ver preregistro-ciclo.md. Reusa as medidas de fator de toro.py.
Uso:
    python ciclo.py sintetico            # valida o método em formas artificiais, sem o modelo
    python ciclo.py modelo saida.json    # roda o teste pré-registrado
"""
import json, sys, time
import numpy as np
from toro import medir_fator as _medir_fator, classificar as _classificar, arred, PREFIXO, CAMADAS_PRINCIPAIS, SEMENTE

N_NULO = 1000
PCTL = 99
FECHAMENTO_MAX = 1.5  # emenda 1: ciclo exige que o último ponto encoste no primeiro

FAMILIAS = {
    "dias": (["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"],
             "controle", "ciclo"),
    "números": (["um", "dois", "três", "quatro", "cinco", "seis", "sete"], "controle", "linha"),
    "planta": (["semente", "broto", "muda", "árvore", "flor", "fruto"], "teste", "ciclo"),
    "vida humana": (["nascimento", "bebê", "criança", "adolescente", "adulto", "idoso", "morte"], "teste", None),
}


def medir_fator(X):
    """Medidas do pré-registro 2 mais o fechamento: d(primeiro, último) / mediana dos passos consecutivos."""
    m = _medir_fator(X)
    X = np.asarray(X, dtype=np.float64)
    passos = np.linalg.norm(np.diff(X, axis=0), axis=1)
    m["fechamento"] = float(np.linalg.norm(X[-1] - X[0]) / np.median(passos))
    return m


def classificar(m, lim):
    c = _classificar(m, lim)
    return "indefinido" if c == "ciclo" and m["fechamento"] >= FECHAMENTO_MAX else c


def limiares(nulos):
    return {k: float(np.percentile([n[k] for n in nulos], PCTL)) for k in ("laco", "rho_circular", "rho_linear")}


def sintetico():
    rng = np.random.default_rng(SEMENTE)
    D = 2304

    def mergulhar(Y, r):
        Q, _ = np.linalg.qr(rng.normal(size=(D, Y.shape[1])))
        return Y @ Q.T + r * rng.normal(size=(len(Y), D)) / np.sqrt(D) * np.sqrt(Y.shape[1])

    acertos = total = 0
    for k in (6, 7):
        t = np.arange(k)
        lim = limiares([medir_fator(rng.normal(size=(k, D))) for _ in range(N_NULO)])
        print(f"\nk={k}  limiares={arred(lim)}")
        casos = {
            "círculo": (np.c_[np.cos(2 * np.pi * t / k), np.sin(2 * np.pi * t / k)], "ciclo"),
            "segmento": (np.linspace(-1, 1, k)[:, None], "linha"),
            "arco de 270°": (np.c_[np.cos(np.radians(np.linspace(0, 270, k))),
                                   np.sin(np.radians(np.linspace(0, 270, k)))], "não ciclo"),
            "arco de 180°": (np.c_[np.cos(np.radians(np.linspace(0, 180, k))),
                                   np.sin(np.radians(np.linspace(0, 180, k)))], "não ciclo"),
            "curva em U (aberta)": (np.c_[np.linspace(-1, 1, k), np.linspace(-1, 1, k) ** 2], "não ciclo"),
        }
        for nome, (Y, prev) in casos.items():
            for r in (0.15, 0.5):
                m = medir_fator(mergulhar(Y, r))
                c = classificar(m, lim)
                ok = c == prev or (prev == "não ciclo" and c != "ciclo")
                acertos += ok; total += 1
                print(f"  {nome:22s} ruído {r:.2f}: {c:10s} fechamento {m['fechamento']:.2f}  {'ok' if ok else 'ERRO'}")
        falsos = sum(classificar(medir_fator(rng.normal(size=(k, D))), lim) != "indefinido" for _ in range(1000))
        print(f"  nulo novo: {falsos}/1000 classificados como ciclo ou linha")
    print(f"\nacertos: {acertos}/{total}")


def modelo(saida):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from analise import SUBSTANTIVOS

    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tok.padding_side = "right"
    mdl = AutoModel.from_pretrained("google/gemma-2-2b", dtype=torch.float32)
    mdl.eval()
    pref = tok(PREFIXO).input_ids
    n_pref = len(pref)
    todas = list(range(mdl.config.num_hidden_layers + 1))

    familia_palavras = {w for ws, _, _ in FAMILIAS.values() for w in ws}
    vocab = sorted(set(SUBSTANTIVOS) - familia_palavras)
    palavras = sorted(familia_palavras | set(vocab))
    reps = {}
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(palavras), 64):
            lote = palavras[i:i + 64]
            enc = tok([f"{PREFIXO} {w}" for w in lote], return_tensors="pt", padding=True)
            assert all(enc.input_ids[j, :n_pref].tolist() == pref for j in range(len(lote)))
            hs = torch.stack(mdl(**enc, output_hidden_states=True).hidden_states)  # (L, B, T, d)
            m = enc.attention_mask.clone()
            m[:, :n_pref] = 0
            m = m[None, :, :, None].float()
            media = ((hs * m).sum(2) / m.sum(2)).numpy()  # (L, B, d)
            for j, w in enumerate(lote):
                reps[w] = media[:, j]
    print(f"{len(palavras)} palavras medidas em {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(SEMENTE)
    tamanhos = sorted({len(ws) for ws, _, _ in FAMILIAS.values()})
    grupos = {k: [rng.choice(vocab, size=k, replace=False) for _ in range(N_NULO)] for k in tamanhos}
    lim = {(k, L): limiares([medir_fator(np.stack([reps[w][L] for w in g])) for g in grupos[k]])
           for k in tamanhos for L in CAMADAS_PRINCIPAIS}

    res = {"prefixo": PREFIXO, "n_nulo": N_NULO, "percentil": PCTL, "vocab_nulo": len(vocab), "familias": {}}
    for nome, (ws, papel, prev) in FAMILIAS.items():
        camadas = []
        for L in todas:
            X = np.stack([reps[w][L] for w in ws])
            m = medir_fator(X)
            linha = {"camada": L, **arred(m)}
            if L in CAMADAS_PRINCIPAIS:
                linha["limiar"] = arred(lim[(len(ws), L)])
                linha["classe"] = classificar(m, lim[(len(ws), L)])
            if nome == "vida humana":  # exploratório
                d = np.linalg.norm(X - X[-1], axis=1)[:-1]
                linha["posto_nascimento_entre_vizinhos_de_morte"] = int((d < d[0]).sum() + 1)
            camadas.append(linha)
        res["familias"][nome] = {"palavras": ws, "papel": papel, "previsao": prev, "camadas": camadas}

    principais = lambda n: {c["camada"]: c["classe"] for c in res["familias"][n]["camadas"] if "classe" in c}
    validas = [L for L in CAMADAS_PRINCIPAIS
               if principais("dias")[L] == "ciclo" and principais("números")[L] == "linha"]
    res["camadas_validas"] = validas
    for nome in FAMILIAS:
        cl = {principais(nome)[L] for L in validas}
        res["familias"][nome]["classe_final"] = (cl.pop() if len(cl) == 1 else "mista") if validas else "inconclusivo"
    vh = res["familias"]["vida humana"]["classe_final"]
    res["leitura"] = {"linha": "H3-mundo", "ciclo": "H3-ciclo"}.get(vh, "nenhuma")

    with open(saida, "w") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    for nome, f in res["familias"].items():
        print(f"\n{nome} ({f['papel']}, previsto: {f['previsao']})  classe final: {f['classe_final']}")
        for c in f["camadas"]:
            if "classe" in c:
                extra = f"  posto nasc.={c['posto_nascimento_entre_vizinhos_de_morte']}" if nome == "vida humana" else ""
                print(f"  camada {c['camada']:2d}: {c['classe']:10s} laço {c['laco']:.3f}/{c['limiar']['laco']:.3f}  "
                      f"ρc {c['rho_circular']:+.2f}/{c['limiar']['rho_circular']:+.2f}  "
                      f"ρl {c['rho_linear']:+.2f}/{c['limiar']['rho_linear']:+.2f}{extra}")
    print(f"\ncamadas válidas: {validas}  |  leitura: {res['leitura']}")


if __name__ == "__main__":
    if sys.argv[1] == "sintetico":
        sintetico()
    else:
        modelo(sys.argv[2])
