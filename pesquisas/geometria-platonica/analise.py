"""Teste pré-registrado: famílias de conceitos formam sólidos de Platão no Gemma 2 2B?

Ver preregistro.md. Requer torch e transformers, e acesso ao google/gemma-2-2b.
Uso: python analise.py saida.json
"""
import itertools, json, math, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TEMPLATE = "Pense em: {}"
CAMADAS_PRINCIPAIS = [6, 13, 20]
N_NULO = 2000
SEMENTE = 20261209

FAMILIAS = {
    "estações": ["primavera", "verão", "outono", "inverno"],
    "direções": ["norte", "sul", "leste", "oeste", "cima", "baixo"],
    "planetas": ["Mercúrio", "Vênus", "Terra", "Marte", "Júpiter", "Saturno", "Urano", "Netuno"],
    "meses": ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
              "setembro", "outubro", "novembro", "dezembro"],
    "números": ["um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze",
                "doze", "treze", "catorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove", "vinte"],
}

SUBSTANTIVOS = """casa mesa cadeira porta janela livro caderno caneta lápis papel carta jornal revista
copo prato garfo faca colher panela xícara garrafa caixa bolsa mochila sapato camisa calça vestido
chapéu óculos relógio anel colar chave cama travesseiro cobertor tapete espelho quadro lâmpada vela
sofá armário gaveta prateleira escada parede telhado chão jardim quintal rua praça ponte estrada
cidade vila bairro escola igreja hospital mercado loja padaria farmácia banco teatro cinema museu
biblioteca fábrica escritório fazenda sítio floresta campo montanha rio lago mar praia ilha deserto
pedra areia terra barro árvore flor folha galho raiz semente fruta maçã banana laranja uva pera
limão abacaxi morango tomate cebola alho batata cenoura arroz feijão pão bolo queijo leite café chá
açúcar sal mel ovo carne peixe frango sopa vinho cerveja suco água gelo fogo fumaça vento chuva
neve nuvem trovão raio sol lua estrela céu sombra luz cor cachorro gato cavalo vaca porco ovelha
galinha pato pássaro coruja águia cobra sapo peixinho baleia tubarão abelha formiga mosca borboleta
aranha leão tigre urso lobo raposa macaco elefante girafa zebra coelho rato tartaruga homem mulher
menino menina criança bebê pai mãe irmão irmã avô avó tio tia primo amigo vizinho professor aluno
médico enfermeiro advogado juiz policial soldado padeiro cozinheiro pintor músico poeta escritor
ator cantor dançarino pescador marinheiro piloto motorista carteiro rei rainha príncipe princesa
cabeça cabelo olho nariz boca dente língua orelha pescoço ombro braço mão dedo unha perna joelho
pé coração pulmão sangue osso pele voz sorriso lágrima sonho ideia memória pensamento palavra
frase história música canção dança jogo bola brinquedo boneca pipa bicicleta carro ônibus trem
avião barco navio foguete motor roda volante pneu ferramenta martelo prego serrote tesoura agulha
linha fio corda rede balde vassoura sabão toalha escova pente perfume dinheiro moeda preço conta
trabalho emprego salário festa presente aniversário viagem mala passaporte mapa bússola caminho
destino tempo hora minuto segundo dia noite manhã tarde semana ano século verdade mentira medo
coragem alegria tristeza raiva amor saudade paz guerra lei regra ordem governo país povo nação
bandeira hino língua sotaque computador telefone tela teclado internet mensagem foto câmera filme""".split()

def formas_ideais(k):
    """Formas candidatas com k vértices, como matrizes k x dim."""
    phi = (1 + 5 ** 0.5) / 2
    f = {}
    if k == 4:
        f["tetraedro"] = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    if k == 6:
        f["octaedro"] = [(s * (i == 0), s * (i == 1), s * (i == 2)) for i in range(3) for s in (1, -1)]
    if k == 8:
        f["cubo"] = list(itertools.product((1, -1), repeat=3))
    if k == 12:
        f["icosaedro"] = [p for a in (1, -1) for b in (phi, -phi) for p in ((0, a, b), (a, b, 0), (b, 0, a))]
    if k == 20:
        f["dodecaedro"] = list(itertools.product((1, -1), repeat=3)) + [
            p for a in (1 / phi, -1 / phi) for b in (phi, -phi) for p in ((0, a, b), (a, b, 0), (b, 0, a))]
    f["polígono regular"] = [(math.cos(2 * math.pi * i / k), math.sin(2 * math.pi * i / k)) for i in range(k)]
    f["simplex regular"] = np.eye(k).tolist()
    f["linha"] = [(i,) for i in range(k)]
    return {n: np.array(v, dtype=float) for n, v in f.items()}

PLATAO = {"tetraedro", "octaedro", "cubo", "icosaedro", "dodecaedro"}

def assinatura(X):
    """Espectro de variância (k-1 valores) e distâncias normalizadas ordenadas."""
    X = np.asarray(X, dtype=np.float64)
    k = len(X)
    C = X - X.mean(0)
    s = np.linalg.svd(C, compute_uv=False) ** 2
    s = np.pad(s, (0, max(0, k - 1 - len(s))))[: k - 1]
    s = s / s.sum()
    d = np.array([np.linalg.norm(C[i] - C[j]) for i in range(k) for j in range(i + 1, k)])
    d = np.sort(d / np.sqrt((d ** 2).mean()))
    return s, d

def desajuste(a, b):
    return float(np.abs(a[0] - b[0]).sum() + np.abs(a[1] - b[1]).mean())

def main(saida):
    dev = "cpu"
    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", dtype=torch.float32, device_map=dev)
    model.eval()
    familia_palavras = {w for ws in FAMILIAS.values() for w in ws}
    nulo_vocab = sorted({w for w in SUBSTANTIVOS if w not in familia_palavras})
    palavras = sorted(familia_palavras | set(nulo_vocab))
    reps = {}
    with torch.no_grad():
        for i in range(0, len(palavras), 32):
            lote = palavras[i:i + 32]
            for w in lote:
                ids = tok(TEMPLATE.format(w), return_tensors="pt")
                hs = model(**ids, output_hidden_states=True).hidden_states  # 27 x (1, T, d)
                reps[w] = torch.stack([h[0, -1] for h in hs]).numpy()  # (27, d)
    nL = next(iter(reps.values())).shape[0]
    rng = np.random.default_rng(SEMENTE)
    resultado = {"template": TEMPLATE, "n_nulo": N_NULO, "vocab_nulo": len(nulo_vocab), "familias": {}}
    for nome, ws in FAMILIAS.items():
        k = len(ws)
        ideais = {n: assinatura(v) for n, v in formas_ideais(k).items()}
        nulos = [rng.choice(nulo_vocab, size=k, replace=False) for _ in range(N_NULO)]
        por_camada = []
        for L in range(nL):
            sig = assinatura(np.stack([reps[w][L] for w in ws]))
            fam = {n: desajuste(sig, ideal) for n, ideal in ideais.items()}
            nul = {n: [] for n in ideais}
            for g in nulos:
                sg = assinatura(np.stack([reps[w][L] for w in g]))
                for n, ideal in ideais.items():
                    nul[n].append(desajuste(sg, ideal))
            linha = {"camada": L, "espectro_top3": [round(float(x), 3) for x in sig[0][:3]], "formas": {}}
            for n in ideais:
                arr = np.array(nul[n])
                p = float(((arr <= fam[n]).sum() + 1) / (len(arr) + 1))
                linha["formas"][n] = {"desajuste": round(fam[n], 3), "p": round(p, 4),
                                      "nulo_mediana": round(float(np.median(arr)), 3)}
            melhor = min(fam, key=fam.get)
            linha["melhor_forma"] = melhor
            por_camada.append(linha)
        platao = next(n for n in ideais if n in PLATAO)
        passa = []
        for L in CAMADAS_PRINCIPAIS:
            r = por_camada[L]
            ok = (r["melhor_forma"] == platao and r["formas"][platao]["p"] < 0.003
                  and r["formas"][platao]["desajuste"] < 0.5)
            passa.append({"camada": L, "passa": ok})
        resultado["familias"][nome] = {"k": k, "solido": platao, "palavras": ws,
                                       "camadas": por_camada, "decisao": passa}
    resultado["familias_que_passam"] = [n for n, f in resultado["familias"].items()
                                        if any(x["passa"] for x in f["decisao"])]
    resultado["H1_apoio_geral"] = len([n for n in resultado["familias_que_passam"] if n != "estações"]) >= 3
    with open(saida, "w") as fh:
        json.dump(resultado, fh, ensure_ascii=False, indent=1)
    for nome, f in resultado["familias"].items():
        print(f"\n{nome} ({f['k']} vértices, sólido: {f['solido']})")
        for L in CAMADAS_PRINCIPAIS:
            r = f["camadas"][L]
            fs = "  ".join(f"{n}={v['desajuste']:.2f} (p={v['p']:.3f})" for n, v in r["formas"].items())
            print(f"  camada {L:2d}: melhor={r['melhor_forma']:16s} top3={r['espectro_top3']}  {fs}")
    print("\nFamílias que passam:", resultado["familias_que_passam"], "| apoio geral a H1:", resultado["H1_apoio_geral"])

if __name__ == "__main__":
    main(sys.argv[1])
