# Pré-registro 4: o ciclo dos dias e dos meses aparece num plano pequeno do modelo?

*Escrito em 2026-12-09, depois do resultado do [pré-registro 2](preregistro-toro.md) e antes de qualquer medição deste teste no modelo.*

## De onde vem este teste

No pré-registro 2, dias, horas e meses saíram como **linha**: o modelo guardava a ordem, mas não fechava a volta. Aquela medida tinha duas limitações, já anotadas lá:
- usava a média de todos os tokens da expressão e olhava 10 direções principais ao mesmo tempo;
- círculos de dias e meses já foram achados em modelos de linguagem, mas em **poucas dimensões específicas** (Engels et al., 2024, *Not All Language Model Features Are Linear*). Num espaço maior, outras variações podem esconder o círculo.

Este teste procura o ciclo **num plano**: duas das cinco direções principais de cada família.

## Hipótese

**H4.** Num plano formado por duas das cinco direções principais, os dias da semana e os meses do ano formam um **polígono percorrido em ordem**, com o último encostando no primeiro: domingo em segunda, dezembro em janeiro.

**H0.** A ordem real das palavras não forma um polígono melhor do que ordens embaralhadas das mesmas palavras.

**Controles lineares:** os números de 1 a 7 e de 1 a 12, que têm ordem mas não dão a volta. Eles não podem sair como ciclo. Se saírem, o método está criando círculos onde não há, e a camada é descartada.

## Material

- **Modelo:** Gemma 2 2B base, float32, o mesmo dos testes anteriores, carregado sem a camada de saída.
- **Duas línguas**, com as mesmas famílias:

| Família | Português | Inglês | k | Papel |
|---|---|---|---|---|
| dias | segunda-feira … domingo | Monday … Sunday | 7 | teste |
| meses | janeiro … dezembro | January … December | 12 | teste |
| números 1–7 | um … sete | one … seven | 7 | controle dos dias |
| números 1–12 | um … doze | one … twelve | 12 | controle dos meses |

- **Frases:** 20 por língua, fixadas no código (`FRASES` em [subespaco.py](subespaco.py)), como "Ela escreveu {} no quadro." e "She wrote {} on the board.". Nenhuma frase tem números escritos, e todas aceitam qualquer palavra das quatro famílias.
- **Representação:** a média do fluxo residual nos tokens da palavra, em cada frase. Os tokens são achados pelas posições dos caracteres; conferi com o tokenizador que o trecho bate com a palavra nos 1520 casos. O **centroide** de uma palavra é a média dela nas 20 frases.

## Medida

Para cada família, língua e camada:

1. As cinco direções principais dos centroides. Cada par dessas direções forma um plano, e são 10 planos.
2. Em cada plano, os pontos viram números complexos, e calcula-se **F**: a fração da variância do plano explicada por um polígono regular percorrido na ordem do mundo, nos dois sentidos. F = 1 para um círculo perfeito em ordem. A estatística é o maior F entre os 10 planos.
3. **Nulo:** a mesma estatística, com a mesma busca de planos, para 1000 ordens embaralhadas das mesmas palavras. p = fração do nulo com F maior ou igual ao observado. Como a escolha do plano está dentro do nulo, ela não infla o resultado.
4. **Emenda:** no plano escolhido, R = distância entre a última e a primeira palavra dividida pela distância média entre vizinhas. Num círculo, R ≈ 1. Numa reta ou num arco que não fecha, R é bem maior.

## Regra de decisão

- **Uma família é ciclo** numa camada se p < 0,01 **e** R < 1,5.
- **Camadas principais:** 6, 13 e 20. Uma camada principal só é **válida** para dias se os números 1–7 **não** forem ciclo nela, e para meses se os números 1–12 não forem ciclo nela.
- **Uma família confirma** numa língua se for ciclo em pelo menos uma camada principal válida.
- **H4 recebe apoio** se, em pelo menos uma das duas línguas, **dias e meses** confirmarem.
- As demais camadas são exploratórias.

## O que o resultado não decide

- **Se der positivo:** o modelo fecha o ciclo num plano, mas não na geometria como um todo. Junto com o pré-registro 2, a leitura seria que a forma do mundo está lá, mas como uma peça pequena dentro de uma geometria maior, o que é a ideia das "peças combinadas" que motivou o toro.
- **Se der negativo:** o ciclo não está nas cinco direções principais destas famílias. Pode estar em direções de variância menor, que só métodos supervisionados ou autoencoders esparsos achariam (Engels et al. usaram esses autoencoders). Também pode ser limite do modelo de 2B.
- **Uma diferença entre as línguas** seria um achado à parte: a forma dependeria de quanto texto de cada língua o modelo viu.

## Emenda 1, antes de medir o modelo (2026-12-09)

O método foi testado em formas artificiais em 2304 dimensões, com um deslocamento próprio de cada frase, ruído de palavra e ruído de frase (`python subespaco.py sintetico`; saída em [validacao-subespaco.txt](validacao-subespaco.txt)). A forma final saiu de duas tentativas que falharam. Nenhuma delas usou dados do modelo.

1. **Primeira tentativa: "dar uma volta em ordem", escolhendo o plano no treino e medindo em frases de teste.** Acertou 11 de 24 casos. Retas e palavras ao acaso também "fechavam". O motivo: o ruído próprio de cada palavra é o mesmo em todas as frases, então separar treino e teste não protege contra escolher um plano favorável.
2. **Segunda tentativa: correlação de ordem circular menos linear, com nulo de permutação.** Acertou 16 de 24. Com 7 pontos, as distâncias circulares e lineares são parecidas demais para separar círculo de reta, e a "ferradura" (uma reta que se curva nas direções principais) passava por ciclo.
3. **Forma final: F de Fourier + emenda R.** Acertou **24 de 24**, com **0 falsos positivos em 100 famílias ao acaso**. O limite R < 1,5 foi escolhido entre os valores sintéticos: círculos com ruído ficaram em até 1,19, e arcos de 270° e ferraduras com 7 pontos ficaram entre 1,81 e 2,09.

| Caso artificial (k = 7 e 12, dois níveis de ruído) | Lido como ciclo? |
|---|---|
| Círculo | sim (todos) |
| Círculo escondido sob ruído de palavra 2× | sim (todos) |
| Reta | não |
| Reta em ferradura | não |
| Arco de 270° | não |
| Palavras ao acaso | não |

## Resultado (2026-12-09, depois do commit a9ef86b)

**H4 não recebeu apoio pela regra**, porque os dias não fecharam em nenhuma língua. Mas **os meses fecharam o ciclo nas duas línguas**, e os controles numéricos nunca saíram como ciclo em nenhuma camada principal.

| Família | Português (camadas 6 · 13 · 20) | Inglês (camadas 6 · 13 · 20) |
|---|---|---|
| **meses** | não · não · **ciclo** (F 0,69, p 0,001, R 1,18) | **ciclo · ciclo · ciclo** (F 0,96 · 0,88 · 0,71; R 1,23 · 1,08 · 0,54) |
| **dias** | não (F 0,48–0,60, p > 0,1, R 3,0–3,6) | não: polígono em ordem (F 0,91, p 0,001 na camada 6), mas **emenda aberta** (R 1,65–2,55) |
| números 1–7 (controle) | não | não |
| números 1–12 (controle) | não (ordem forte, R 4,9–6,1: uma linha) | não (R 2,1–5,9) |

Confirmações pela regra: meses em português (camada 20); meses em inglês (6, 13 e 20); dias em nenhuma.

**Leitura.**
- **Meses de dezembro a janeiro:** em inglês, o círculo aparece em quase todas as camadas (exploratório: 22 das 27). Em português, aparece nas camadas iniciais (1–4) e na 20. É a primeira vez, nesta série de testes, que **a forma do mundo aparece como forma geométrica no modelo**, sob controle e com pré-registro.
- **Dias em inglês:** os sete dias formam um polígono em ordem, mas domingo não encosta em segunda o suficiente.
- **Dias em português:** comportam-se como os números de 1 a 7 (R ≈ 3,3 contra 3,6). *Hipótese exploratória, levantada depois de ver os dados:* em português, os dias **são** números ordinais (segunda, terça, quarta, quinta, sexta-feira), então o modelo os trata como contagem, que não volta. Testável com outra língua que tenha dias ordinais, como o galego ou o grego moderno, contra uma com nomes de deuses, como o espanhol ou o francês.
- **O contraste do pré-registro 2 se explica em parte:** lá, a média sobre a expressão e as 10 direções escondiam o círculo dos meses. Ele está num plano, nas direções principais 1 e 2.
