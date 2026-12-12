"""Que "forma" tem um prompt dentro do Gemma 2 2B?

Decidido antes de olhar os dados:
- Pontos = vetor do residual de cada token do prompt, em cada camada (sem o token <bos>,
  que no Gemma tem norma gigante e dominaria tudo).
- Cada vetor é normalizado para comprimento 1 (olhamos direção, não tamanho), depois centrado.
- Medidas por camada:
    dim_efetiva = razão de participação (soma λ)^2 / soma λ^2  -> "quantas dimensões o prompt ocupa"
    frac_3d     = fração da variância nas 3 maiores direções   -> "quanto dele cabe em 3D"
- Comparação: o prompt de Dallas contra frases-controle com o MESMO número de tokens
  e contra embaralhamentos das palavras do próprio prompt. Nada de escolher tokens a dedo.
"""
import json, random, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "A capital do estado onde fica Dallas é"
CONTROLES = [
    "O menino comeu o bolo que estava na mesa",
    "Ontem choveu muito na cidade onde eu moro",
    "A professora explicou a matéria para a turma",
    "Meu cachorro gosta de correr no parque cedo",
    "O livro que comprei ontem tem capa azul",
    "Ela abriu a janela para entrar um pouco de ar",
    "O trem atrasou porque a linha estava fechada",
    "Nós vamos viajar para a praia no verão",
    "O médico pediu que ele voltasse na semana",
    "A música tocava alto na festa de sábado",
    "O time ganhou o jogo no último minuto",
    "Minha avó faz o melhor café da manhã",
    "O gato dormiu a tarde inteira no sofá",
    "A loja da esquina fecha às oito da noite",
    "O rio que passa pela cidade está cheio",
    "Eles plantaram flores no jardim da escola",
    "O carro vermelho parou em frente à casa",
    "A ponte mais longa do país fica no norte",
    "O presidente do clube falou com os sócios",
    "A língua oficial do país onde fica Lima é",
]
N_EMBARALHADOS = 20
SEMENTE = 20261209


def medidas(H):
    X = H / np.linalg.norm(H, axis=1, keepdims=True)
    X = X - X.mean(0)
    s = np.linalg.svd(X, compute_uv=False) ** 2
    s = s[s > 1e-12]
    return float(s.sum() ** 2 / (s ** 2).sum()), float(s[:3].sum() / s.sum())


def main(saida):
    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", dtype=torch.float32)
    model.eval()

    def estados(texto):
        ids = tok(texto, return_tensors="pt")
        with torch.no_grad():
            out = model(**ids, output_hidden_states=True)
        return [h[0, 1:].float().numpy() for h in out.hidden_states], ids.input_ids.shape[1] - 1

    alvo, n = estados(PROMPT)
    print(f"prompt: {PROMPT!r}  ({n} tokens sem <bos>)", flush=True)

    ctrl = []
    for c in CONTROLES:
        h, m = estados(c)
        if m == n:
            ctrl.append(h)
    print(f"controles com {n} tokens: {len(ctrl)} de {len(CONTROLES)}", flush=True)

    rnd = random.Random(SEMENTE)
    palavras = PROMPT.split()
    emb = []
    while len(emb) < N_EMBARALHADOS:
        p = palavras[:]
        rnd.shuffle(p)
        h, m = estados(" ".join(p))
        if m == n and p != palavras:
            emb.append(h)

    res = []
    for L in range(len(alvo)):
        d, f = medidas(alvo[L])
        dc = [medidas(h[L]) for h in ctrl]
        de = [medidas(h[L]) for h in emb]
        r = dict(camada=L, dim_efetiva=d, frac_3d=f,
                 ctrl_dim=float(np.mean([x[0] for x in dc])), ctrl_3d=float(np.mean([x[1] for x in dc])),
                 ctrl_3d_min=float(min(x[1] for x in dc)), ctrl_3d_max=float(max(x[1] for x in dc)),
                 emb_dim=float(np.mean([x[0] for x in de])), emb_3d=float(np.mean([x[1] for x in de])),
                 max_possivel=n - 1)
        res.append(r)
        print(f"camada {L:2d}: dim_efetiva={d:4.2f} (controles {r['ctrl_dim']:4.2f}, embaralhado {r['emb_dim']:4.2f})"
              f"  em 3D={f:.0%} (controles {r['ctrl_3d']:.0%} [{r['ctrl_3d_min']:.0%}-{r['ctrl_3d_max']:.0%}],"
              f" embaralhado {r['emb_3d']:.0%})", flush=True)

    json.dump(dict(prompt=PROMPT, n_tokens=n, n_controles=len(ctrl), camadas=res),
              open(saida, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "forma_prompt.json")
