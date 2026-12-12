# Pré-registro 13: frases verdadeiras e falsas encaixam igual entre o Gemma e o Qwen?

*Escrito em 2026-12-11, depois do resultado do [teste 12](preregistro-escada.md) e antes de qualquer medição deste teste nos modelos. Antes de escrever, rodaram só:*
- *a montagem das frases, que não usa os modelos;*
- *a validação com dados artificiais;*
- *um teste de fumaça com 4 fatos e 8 frases neutras, descartado.*

## De onde vem

Os testes 8 e 12 mostraram que o mapa de **palavras** tem praticamente o mesmo formato no Gemma, no Qwen e no Pythia, e que esse formato vem do aprendizado. Este teste passa de palavras para **afirmações** e pergunta se a verdade faz diferença nesse encaixe.

**O que já se sabe** (pesquisa de 2026-12-11):
- **Dentro de um modelo** existe uma direção que separa frases verdadeiras de falsas (Marks e Tegmark, 2023), e ela vale para assuntos diferentes (Bürger et al., 2024).
- **Entre modelos:** um detector de verdade levado de um modelo para outro por um giro, aprendido com frases neutras, mantém a maior parte do desempenho. A nota fica em cerca de 0,82, contra 0,87 do detector feito no próprio modelo, em modelos de 4 a 12 bilhões de parâmetros (Alpman e Altun, 2026, [arXiv 2611.41870](https://arxiv.org/abs/2611.41870)). Lá, o giro também transferiu melhor que mapas mais flexíveis.
- **A organização dos eixos de verdade por tipo de fato** é parecida entre Qwen, Llama e Gemma (Vicidomini, 2026, [arXiv 2607.16741](https://arxiv.org/html/2607.16741v2)). O mesmo trabalho alerta que **modelos pequenos sabem poucos fatos**.

**O que não encontrei:** alguém comparar se as frases **verdadeiras** encaixam entre modelos melhor ou pior que as **falsas**. Essa é a pergunta principal deste teste (parte B). A parte A repete, com modelos pequenos e pares mínimos, o resultado já conhecido de que o eixo da verdade atravessa.

## Hipóteses

- **H13a (eixo compartilhado):** um detector de verdade feito no Qwen julga corretamente as frases do Gemma depois de giradas.
- **H13b (a verdade encaixa melhor):** depois do giro, as frases verdadeiras do Gemma caem mais perto das mesmas frases no Qwen do que as falsas caem das suas.
- **H13b' (a falsidade encaixa melhor):** o contrário.
- **H13b⁰ (sem diferença):** verdadeiras e falsas encaixam igual, dentro de ±0,04 de cosseno.

**Como ler H13b.** Se o que os modelos compartilham é o **mundo**, uma frase falsa descreve algo que não está nele, e cada modelo a guardaria do seu jeito: H13b. Se o que compartilham é a **linguagem**, verdadeiras e falsas encaixariam igual: H13b⁰.

## Material

- **Modelos:** Gemma 2 2B base e Qwen 2.5 1.5B base, em float32, como no teste 8.
- **Fatos:** 343, em [frases-verdade.json](frases-verdade.json). Cada fato vira um **par mínimo**: duas frases afirmativas iguais, que diferem só na última palavra (a resposta). A resposta falsa é sorteada entre as respostas da mesma categoria (semente 2026121113).

  | Categoria | Fatos | Exemplo verdadeiro / falso |
  |---|---|---|
  | capital | 44 | The capital of France is Paris. / …is Nairobi. |
  | língua oficial | 44 | The official language of Bulgaria is Bulgarian. / …is Russian. |
  | animal | 63 | The carp is a kind of fish. / …kind of bird. |
  | oposto | 112 | The opposite of love is hate. / …is last. |
  | número | 80 | Between 19 and 86, the larger number is 86. / …is 19. |

  As capitais vêm do teste 11, mais Japão e Egito. Os opostos vêm do teste 9, nas duas direções. Os números têm dois dígitos e casas das dezenas diferentes.
- **Filtro "os dois sabem":** cada modelo dá uma nota a 10 respostas candidatas para o começo da frase: a verdadeira, a falsa e 8 sorteadas da mesma categoria (só 6 para animais e 2 para números). A nota é a soma do log-prob dos tokens da resposta. O fato entra na análise só se **os dois modelos** preferirem a resposta verdadeira a todas as outras. **Pré-condição:** pelo menos 100 fatos passam. Se não passarem, o teste é inconclusivo.
- **Frases neutras:** 1000 frases inteiras do corpus Gutenberg do teste 7, com 8 a 20 palavras, só letras e pontuação simples, terminando em ponto e sorteadas com a semente. Elas servem **só para aprender o giro**, que assim nunca vê frase de fato nem rótulo de verdade.
- **Representação de cada frase:** o fluxo residual no último token, que é o ponto final.
- **Camadas principais:** Gemma 6 → Qwen 6, 13 → 14 e 20 → 22, como nos testes 8 e 12.

## Medidas, em cada camada principal

1. **Giro:** as 1000 frases neutras são centradas e escaladas como no teste 8, e reduzidas às **K = 100** direções principais de cada modelo. O giro é o Procrustes ortogonal, aprendido **só nelas**.
2. **Frases de fato:** são centradas pela média de todas as frases de fato (verdadeiras e falsas juntas, sem rótulo), projetadas nas mesmas 100 direções e, no caso do Gemma, giradas.
3. **Parte B:** para cada fato, d = cos(Gemma girado, Qwen) na frase verdadeira − o mesmo na frase falsa. A estatística é a média de d sobre os fatos.
4. **Parte A:**
   - o **detector** é a diferença entre a média das frases verdadeiras e a das falsas, um vetor sem nenhum ajuste fino;
   - ele é feito em metade dos fatos e testado na outra metade, nas duas trocas, com sorteio estratificado por categoria;
   - **acerto** = a frase verdadeira tem nota maior que a falsa do mesmo par (acaso: 50%);
   - quatro leituras: detector do Qwen nas frases do Qwen (**próprio Qwen**), detector do Gemma nas do Gemma (**próprio Gemma**), detector do Qwen nas frases do Gemma giradas (**transferido**), e o mesmo com **200 giros sorteados** (o nulo).
5. **Incerteza:** bootstrap sobre os fatos, com 2000 reamostragens e intervalos de 99%.

## Regras de decisão

**Parte A**
- **Pré-condição por camada:** próprio Qwen e próprio Gemma com IC inteiro acima de 70%.
- **O detector "atravessa" numa camada se:**
  - a pré-condição vale;
  - o transferido tem IC inteiro acima de 50%;
  - o transferido fica acima do percentil 99 dos 200 giros sorteados.
- **H13a:** se a pré-condição falha em 2 ou mais camadas, o resultado é **inconclusivo**. Se não, é **eixo compartilhado** quando o detector atravessa em pelo menos 2 das 3 camadas, e **eixo não compartilhado** em qualquer outro caso.

**Parte B**, com d por camada:

| Condição | Resultado |
|---|---|
| IC inteiro acima de 0 em pelo menos 2 das 3 camadas, e nenhuma com IC inteiro abaixo de 0 | **verdadeiras encaixam melhor** (H13b) |
| o espelho | **falsas encaixam melhor** (H13b') |
| IC inteiro dentro de ±0,04 em pelo menos 2 das 3 camadas | **sem diferença** (H13b⁰) |
| qualquer outro caso | **indefinido** |

A parte B não depende da pré-condição da parte A. Ela compara frases que os dois modelos sabem, com o mesmo giro.

## Exploratório (não decide nada)

- **d por categoria.**
- **Familiaridade.** Um "verdadeiras encaixam melhor" pode vir só de as frases verdadeiras serem **mais esperadas**, ou seja, mais parecidas com o texto que os modelos leram. Para separar as duas coisas: regressão de d sobre a diferença de log-prob (verdadeira − falsa, média dos dois modelos). O intercepto, que é o d com familiaridade média, indica quanto sobra depois de descontar a familiaridade.
- **Reconhece:** a frase girada do Gemma acha a própria frase no Qwen entre todas as frases de fato? Comparado entre verdadeiras e falsas.
- **K = 50.**

## Antes de medir: validação com dados artificiais

Mundos simulados com 1000 frases neutras e 150 ou 300 fatos, em 2 níveis de ruído. Neles:
- o conteúdo de cada fato é compartilhado pelos dois "modelos";
- a verdade é um eixo (compartilhado ou próprio de cada modelo);
- cada frase tem uma parte própria de cada modelo, de tamanho diferente para verdadeiras e falsas conforme o mundo.

| Mundo | Parte A deve dar | Parte B deve dar |
|---|---|---|
| verdadeiras com menos parte própria (0,3 contra 0,6) | eixo compartilhado | verdadeiras encaixam melhor |
| iguais (0,45 e 0,45) | eixo compartilhado | sem diferença |
| falsas com menos parte própria | eixo compartilhado | falsas encaixam melhor |
| eixo da verdade próprio de cada modelo | eixo não compartilhado | sem diferença |
| diferença pequena (0,42 contra 0,48) | só informativo | só informativo |

**Critério:** pelo menos 90% de acerto e **nenhum sinal invertido**, ou seja, nunca "falsas melhor" onde as verdadeiras são melhores, nem o contrário.

**Resultado: 15/16, nenhum sinal invertido** ([validacao-verdade.txt](validacao-verdade.txt)).
- A diferença pequena, com d entre 0,03 e 0,05, foi detectada nos 4 casos.
- No mundo com eixo próprio, o detector transferido ficou entre 31% e 56%, sempre abaixo do nulo.

**Como o método chegou aqui.**

1. **A faixa de "sem diferença" era ±0,02 e passou para ±0,04.** Na primeira rodada, os mundos sem diferença tinham d perto de 0, mas o intervalo de 99% media cerca de ±0,025. Como ele não cabia na faixa, 7 de 16 mundos saíram "indefinido" em vez de "sem diferença".
2. **O critério era "todos certos" e passou a ser o do teste 8.** Com a faixa nova, ficou 1 erro: um mundo sem diferença, com 300 fatos, sorteou d = +0,019 com intervalo [0,002; 0,037] e saiu "verdadeiras melhor". Para saber se era viés do método, esse mundo foi repetido 30 vezes com outra semente: d médio +0,001, desvio de 0,005, e **nenhum** falso sinal. Foi um sorteio raro, não viés.
3. **O filtro usava todas as respostas da categoria e passou a usar 10.** Com todas, eram 112 candidatas por fato nos opostos, e o Gemma levaria cerca de 4 horas. Com 10 (a verdadeira, a falsa e 8 sorteadas), o filtro continua exigindo que o modelo prefira a verdadeira a 9 alternativas.

**Limites conhecidos do método:**
- O giro vem de frases de livros antigos e é aplicado a frases de fatos curtas. Isso pode piorar o encaixe das duas por igual, mas não favorece nenhuma delas.
- As frases falsas dos opostos às vezes são absurdas ("o oposto de amor é último"), e não só erradas. Por isso há o exploratório por categoria.

## Ordem de execução

```
python verdade.py frases ../../dados/gutenberg frases-verdade.json     # já rodou: execucao-verdade-frases.log
python verdade.py sintetico                                           # já rodou: validacao-verdade.txt
python verdade.py medir gemma ../../dados/verdade
python verdade.py medir qwen  ../../dados/verdade
python verdade.py analise ../../dados/verdade resultado-verdade.json
```

## Resultado

O Gemma levou 2h37 para medir e o Qwen levou 2,5 min. A análise seguiu o código pré-registrado, sem mudanças.

**Portão do conhecimento.** O Gemma sabe 330 dos 343 fatos e o Qwen sabe 331. Os dois sabem 324, bem acima do mínimo de 100. Por categoria: capitais 44/44, línguas 44/44, animais 62/63, opostos 109/112 e números 65/80.

| camadas (Gemma → Qwen) | cos verdadeira | cos falsa | d [IC 99%] | detector do Qwen | detector do Gemma | transferido | giros sorteados (99%) |
|---|---|---|---|---|---|---|---|
| 6 → 6 | 0,513 | 0,524 | −0,011 [−0,022; +0,001] | 0,73 [0,66; 0,78] | 0,94 | 0,86 [0,80; 0,90] | 0,82 |
| 13 → 14 | 0,638 | 0,588 | **+0,049 [+0,036; +0,064]** | 0,97 | 0,97 | **0,98 [0,95; 1,00]** | 0,94 |
| 20 → 22 | 0,658 | 0,549 | **+0,109 [+0,087; +0,133]** | 0,88 | 0,97 | **0,90 [0,85; 0,94]** | 0,87 |

**H13b: verdadeiras encaixam melhor.** O IC fica acima de zero no meio e no fundo (2 de 3 camadas), e nenhum IC fica abaixo de zero. Na camada rasa, a diferença é zero dentro da faixa de equivalência. A vantagem das verdadeiras cresce com a profundidade: +0,05 no meio e +0,11 no fundo.

**H13a: eixo compartilhado.** A pré-condição falha na camada rasa, porque o detector do próprio Qwen tem limite inferior 0,66, abaixo de 0,7. No meio e no fundo, a pré-condição vale e o detector do Qwen lê os estados do Gemma girados (0,98 e 0,90), acima de todos os 200 giros sorteados. O giro foi ajustado só com frases neutras de Gutenberg. O eixo verdadeiro/falso veio junto sem ter sido pedido.

### Exploratório (não decide nada)

- **Por categoria, d (raso / meio / fundo):**
  - Capitais: 0,00 / +0,07 / **+0,38**.
  - Animais: 0,00 / +0,10 / +0,17.
  - Línguas: −0,05 / **+0,18** / +0,04.
  - Opostos: −0,02 / 0,00 / +0,06.
  - Números: 0,00 / −0,02 / 0,00.

  O efeito vem dos fatos sobre o mundo (capitais, animais, línguas). Em opostos ele é fraco. Em números ("o maior entre a e b") ele é nulo. Os dois modelos sabem as respostas de números, mas a frase falsa de número não fica "fora de lugar" no mapa comum.
- **Familiaridade.** Uma parte da diferença acompanha o quanto os modelos preferem a resposta verdadeira (Δlogprob). A inclinação é positiva no meio e no fundo (correlação 0,31 e 0,18). Mesmo assim, na familiaridade média, d continua +0,049 e +0,109, com IC acima de zero. Familiaridade não explica tudo.
- **Reconhece (vizinho mais próximo entre os 324 pares).** Fica baixo para os dois tipos: 5–7% para verdadeiras e 8–12% para falsas. Isso já era esperado: as frases de um par mínimo diferem por uma palavra e há muitas frases quase iguais. As falsas são reconhecidas um pouco mais. Uma leitura possível é que a palavra errada, sorteada, deixa a frase mais "única".
- **K=50.** Mesmo padrão: −0,019 / +0,035 / +0,134. Na camada rasa o IC fica levemente abaixo de zero com K=50, o que não aconteceu com K=100.
