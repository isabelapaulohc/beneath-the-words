# Pré-registro 15: a conta errada fica no lugar por ser conta, ou porque a resposta já estava na frase?

*Escrito em 2026-12-12, depois do [teste 14](preregistro-crenca.md) e da [síntese](sintese.md), e antes de qualquer medição deste teste. Antes de escrever, rodaram só:*
- *a montagem dos itens, que não usa os modelos;*
- *a validação com dados artificiais;*
- *dois testes de fumaça, descartados e descritos em "Antes de medir".*

## De onde vem

No teste 13, as frases verdadeiras encaixaram melhor entre o Gemma e o Qwen do que as falsas, com uma exceção exploratória: nas **comparações de números** ("Entre 19 e 86, o maior é 19"), a vantagem foi **zero**, embora os dois modelos soubessem a resposta. Numa análise posterior, também exploratória (65 pares, sem intervalos), o detector de verdade **pegou** essas mesmas frases falsas na camada do meio: 86–88% dentro de cada modelo e 91% do Gemma girado para o Qwen. A frase leva a marca de falsa sem sair do lugar no mapa comum.

Há duas explicações para a conta errada não sair do lugar:
- **conhecimento:** o mapa comum guarda o que o modelo **sabe** sobre o mundo, e não o que ele **calcula**. Uma geografia errada sai do lugar; uma conta errada, não;
- **conteúdo novo:** na frase falsa de número, a resposta errada **já tinha aparecido no começo** (o 19). Na de capital, ela é uma cidade nova, sem relação com o resto ("A capital da França é Nairóbi"). O mapa pode reagir ao que não combina com o contexto, e não à falsidade.

No teste 13, as duas explicações faziam a mesma previsão. Este teste as separa.

## Por que importa para alinhamento

Se modelos passarem a trocar estados internos em vez de texto, por uma ponte como o nosso giro, alguém precisa vigiar essas mensagens. Há dois vigias possíveis: um que pergunta se a mensagem **parece normal** no mapa comum (o encaixe) e um que lê a **direção da verdade** (o detector). Se a dissociação vista nos números for real, o primeiro vigia tem um ponto cego e o segundo não.

## Desenho: 2 × 2

Toda frase menciona **duas opções**, e a verdadeira é uma delas. A falsa repete a outra opção (**eco**) ou traz uma **terceira** coisa, não mencionada (**novo**):

| | eco: a resposta falsa já apareceu | novo: a resposta falsa é nova |
|---|---|---|
| **conta** | Between 19 and 86, the larger number is **19**. | Between 19 and 86, the larger number is **47**. |
| **mundo** | Of Curitiba and Recife, the capital of Paraná is **Recife**. | Of Curitiba and Recife, the capital of Paraná is **Natal**. |

A verdadeira é a mesma frase nas duas colunas ("…is 86.", "…is Curitiba."). Por isso cada item dá um par eco e um par novo, comparáveis dentro do item.

| A explicação | prevê nas células que decidem |
|---|---|
| **conhecimento** | mundo-eco: a verdadeira encaixa melhor; conta-novo: sem diferença |
| **conteúdo novo** | mundo-eco: sem diferença; conta-novo: a verdadeira encaixa melhor |

**Quinta célula, a soma** ("23 + 45 = **68**" / "23 + 45 = **71**"). Foi acrescentada por sugestão da autora, antes de medir. Nela, nem a verdadeira nem a falsa aparecem antes, exatamente como na frase de capital do teste 13 ("A capital da França é Paris / Nairóbi"). É a comparação mais direta entre **conta** e **fato do mundo**, sem nenhuma diferença de eco:
- **conhecimento** prevê que a soma errada **fica no lugar**;
- **conteúdo novo** prevê que ela **sai do lugar**, como a capital.

## Material

- **Modelos, camadas, frases neutras e giro:** os do teste 13.
  - Gemma 2 2B e Qwen 2.5 1.5B, em float32.
  - Camadas Gemma 6 → Qwen 6, 13 → 14 e 20 → 22.
  - Giro Procrustes em K = 100, aprendido só nas 1000 frases neutras, cujos estados já existem (`../../dados/verdade`).
- **Itens:** [frases-conta.json](frases-conta.json), com a semente 2026121215.
  - **420 contas:** pares de números de dois dígitos, com dezenas diferentes. O "novo" é um terceiro número de dois dígitos, com dezena diferente das duas.
  - **479 fatos do mundo:** as capitais regionais do teste 14. As duas outras capitais (eco e novo) são sorteadas entre as do mesmo país. A ordem das duas opções é sorteada.
  - **300 somas:** a + b, com a e b entre 10 e 49. A falsa é a soma certa mais um desvio sorteado entre −9 e +9, nunca 0. Como só há uma falsa, ela ocupa os lugares de eco e de novo, e só se lê a célula "soma".
- **Filtro "os dois sabem":** cada modelo dá uma nota às três respostas (verdadeira, eco e novo) depois do começo da frase, como no teste 14. O item entra se **os dois** derem à verdadeira nota maior que às duas falsas.
- **Pré-condição:** pelo menos **150 itens sabidos em cada tipo** (conta e mundo). A soma tem a sua própria pré-condição de 150. Se ela falhar, só a soma fica inconclusiva e sai da análise. Com menos, o teste é inconclusivo. O número 150 vem da validação do teste 14: com cerca de 150 itens, o intervalo de 99% cabe na faixa de ±0,04.

## Medidas, em cada camada e célula

1. **d** = cos(Gemma girado, Qwen) na verdadeira − o mesmo na falsa (eco ou novo). A estatística é a média sobre os itens da célula. As frases de fato são centradas no **meio entre as verdadeiras e as falsas**: metade do peso para a média das verdadeiras, um quarto para cada falsa. Ver "Antes de medir".
2. **Detector:** diferença de médias (verdadeira − falsa), feito com as duas falsas juntas, em 2 partes estratificadas por tipo. Leituras: o próprio Qwen, e o detector do Qwen nas frases do Gemma giradas (**transferido**), com o nulo de 200 giros sorteados.
3. Bootstrap sobre os itens, com 2000 reamostragens e intervalos de 99%.

## Regras de decisão

**Rótulo de cada célula** (regra dos testes 13 e 14):
- **verdadeira encaixa melhor:** IC inteiro acima de 0 em ≥ 2 das 3 camadas, e nenhuma com IC inteiro abaixo;
- **falsa encaixa melhor:** o espelho;
- **sem diferença:** IC inteiro dentro de ±0,04 em ≥ 2 camadas;
- **indefinido:** qualquer outro caso.

**H15 (por que a conta errada fica no lugar):**

| mundo-eco | conta-novo | resultado |
|---|---|---|
| verdadeira encaixa melhor | sem diferença | **conhecimento** |
| sem diferença | verdadeira encaixa melhor | **conteúdo novo** |
| verdadeira encaixa melhor | verdadeira encaixa melhor | **os dois** |
| qualquer outra combinação | | **indefinido** |

**H15d (a dissociação, na célula conta-eco, que repete o caso do teste 13):**
- **dissociação: o encaixe não vê, o detector vê:** conta-eco sai "sem diferença", **e** o detector transferido tem IC inteiro acima de 50% e fica acima do percentil 99 dos giros sorteados em ≥ 2 camadas;
- **sem dissociação: o encaixe também vê:** conta-eco sai "verdadeira encaixa melhor";
- **sem dissociação: nenhum dos dois vê:** conta-eco sai "sem diferença" e o detector não atravessa;
- **indefinido:** qualquer outro caso.

**H15s (a soma), separada de H15:**
- **a soma errada sai do lugar:** a célula "soma" sai "verdadeira encaixa melhor". Isso apoia o conteúdo novo;
- **a soma errada fica no lugar:** ela sai "sem diferença". Isso apoia o conhecimento;
- **indefinido** ou **inconclusivo** nos outros casos.

**Leituras esperadas, escritas antes:** mundo-novo deve sair "verdadeira encaixa melhor", que é a réplica do teste 13. Ele não entra na decisão.

## Exploratório (não decide nada)

- d(novo) − d(eco) pareado por item, em cada tipo.
- O detector do próprio Qwen em cada célula.

## Antes de medir

**1. Validação com dados artificiais** ([validacao-conta.txt](validacao-conta.txt)): mundos com 150 ou 300 itens por tipo, em 2 níveis de ruído.

| Mundo | H15 deve dar | H15d deve dar |
|---|---|---|
| só os fatos do mundo saem do lugar | conhecimento | dissociação |
| só o conteúdo novo sai do lugar | conteúdo novo | dissociação |
| os dois | os dois | dissociação |
| a conta também sai do lugar, mesmo em eco | os dois | sem dissociação: o encaixe também vê |
| a conta não tem eixo de verdade | conhecimento | sem dissociação: nenhum dos dois vê |

Em todos os mundos, a soma segue a célula conta-novo, porque as duas explicações fazem a mesma previsão para elas. H15s tem de dar "fica no lugar" quando conta-novo não sai do lugar, e "sai do lugar" quando sai.

**Resultado final: 58 de 60 rótulos certos, nenhum sinal invertido.**
- **Primeira rodada,** sem a soma e com a média simples: 39 de 40.
- **Com a soma,** 57 de 60. Dois dos erros vieram do mundo "os dois" com 300 itens: conta-eco deu d de +0,018 e +0,021, com intervalo acima de 0, onde devia ser zero. A suspeita era o centro. Com uma verdadeira e duas falsas por item, a média simples fica mais perto das falsas, e a verdadeira ganha uma vantagem artificial. Por isso o centro passou a ser o **meio entre verdadeiras e falsas**, o que dá 58 de 60.
- **Os dois erros restantes:**
  - conhecimento, 150 itens, ruído alto: conta-novo deu −0,023 e o intervalo saiu da faixa de ±0,04, então H15 saiu "indefinido";
  - os dois, 300 itens, ruído alto: conta-eco deu +0,018.
- **Viés ou acaso?** O mundo "os dois" e o "conteúdo novo" foram repetidos 20 vezes cada, com o centro novo. A média de conta-eco ficou em −0,0000 e +0,0006, com desvio de 0,005 a 0,008, e **nenhum** falso positivo em 40. Os erros foram sorteios raros.

**2. Teste de fumaça** com os 8 primeiros itens nos dois modelos reais. Todos são contas.
- **O que mudou:** o Gemma preferiu a resposta certa em só 5 dos 8 e o Qwen em 6. Com 3 candidatas, as contas são mais difíceis que as do teste 13, que tinha 2. Por isso o número de contas subiu de 260 para 420, para que o mínimo de 150 sabidas seja alcançável.
- **Um erro corrigido:** a análise não cortava os itens no teste de fumaça.

**3. Teste do caminho da análise** com o Qwen dos dois lados, duas vezes: 40 itens sem a soma, e 36 itens (12 de cada tipo) com ela. O d deu exatamente zero, como devia. Esses testes mostraram o detector do próprio Qwen em 10 a 16 itens por célula, com intervalos largos (por exemplo, de 10% a 90% na conta-eco). Nada disso foi usado para escrever as regras.

**Limites conhecidos:**
- **"Novo" nas contas** é um número fora das opções, ou seja, uma resposta que nem estava em jogo. Ele é "mais errado" que o eco. O mesmo vale para o mundo, e é exatamente o que a explicação do conteúdo novo diz.
- **O detector mistura as quatro células** no treino. Ele não é um detector de contas: é o mesmo vigia para tudo.
- **As células conta e mundo** têm itens diferentes. A comparação principal é dentro de cada célula (verdadeira × falsa).

## Ordem de execução

```
python conta.py frases frases-conta.json                    # já rodou (1199 itens): execucao-conta-frases.log
python conta.py sintetico                                   # já rodou: validacao-conta.txt
LOTE=200 python conta.py pontuar gemma ../../dados/conta
LOTE=200 python conta.py pontuar qwen  ../../dados/conta
LOTE=200 python conta.py estados gemma ../../dados/conta
LOTE=200 python conta.py estados qwen  ../../dados/conta
python conta.py analise ../../dados/conta ../../dados/verdade resultado-conta.json
```

## Resultado

A medição levou 32 minutos e a análise seguiu o código descrito acima. **Uma ressalva de procedimento:** este pré-registro **não** entrou em commit antes da medição, como nos outros testes. O commit só foi feito depois. A ordem fica registrada pela data de modificação dos arquivos: `preregistro-conta.md` às 10:26:21, `conta.py` às 10:22:45, e o log da medição começa depois e termina às 10:59:33.

**Pré-condições:** valem. Os dois modelos sabem 324 contas, 245 fatos do mundo e as 300 somas.

| Célula | d raso (6 → 6) | d meio (13 → 14) | d fundo (20 → 22) | rótulo | detector transferido (meio) |
|---|---|---|---|---|---|
| conta, eco ("…o maior é **19**") | −0,003 | −0,010 | +0,007 | sem diferença | **97%** (99% dos sorteados: 90%) |
| conta, novo ("…o maior é **47**") | **+0,053** | **+0,087** | **+0,048** | verdadeira encaixa melhor | 100% |
| mundo, eco ("…de Paraná é **Recife**") | 0,000 | +0,010 | +0,019 | verdadeira encaixa melhor | 82% (sorteados: 86%) |
| mundo, novo ("…de Paraná é **Natal**") | −0,017 | +0,024 | **+0,090** | sem diferença (ver abaixo) | 98% |
| soma ("23 + 45 = **71**") | −0,001 | −0,002 | −0,005 | sem diferença | **53%** (sorteados: 57%) |

- **H15: os dois.** As duas células que decidem saíram "verdadeira encaixa melhor", mas com **tamanhos muito diferentes**. O conteúdo novo pesa muito: conta-novo dá +0,05 a +0,09. O conhecimento pesa pouco: mundo-eco dá +0,01 a +0,02. Quando a capital errada já tinha sido mencionada, a vantagem da verdadeira quase some, mesmo sendo um fato do mundo.
- **H15d: sem dissociação, nenhum dos dois vê.** Na conta-eco, o encaixe não vê nada, como no teste 13. O detector transferido acerta **97% no meio**, acima de todos os giros sorteados, mas só nessa camada: 52% no raso e 68% no fundo. A regra pedia 2 camadas. O resultado do teste 13 (91% no meio) se repete, mas **fica restrito à camada do meio**.
- **H15s: a soma errada fica no lugar.** E mais: **nem o detector a vê** (50–53% nas três camadas, contra 57% dos sorteados). Os dois modelos sabem as 300 somas, ou seja, preferem a certa, mas "23 + 45 = 71" não tem a marca de falsa na direção da verdade, nem dentro de cada modelo (o detector do Qwen dá 55–58%).
- **A réplica esperada falhou pela regra.** Mundo-novo saiu "sem diferença", porque o raso e o meio ficaram dentro da faixa de ±0,04. Isso aconteceu mesmo com o fundo em +0,09, e com o raso negativo. O padrão é o do teste 13 (−0,01 / +0,05 / +0,11): cresce com a profundidade. Aqui a falsa nova é uma capital **do mesmo país**, mais crível que a do teste 13, que vinha de qualquer país.

### Leitura

1. **O que mais tira uma frase falsa do lugar no mapa comum é a resposta não combinar com a frase**, e não a falsidade em si. Uma resposta fora das opções mencionadas (o 47 entre 19 e 86) sai do lugar com força. Uma resposta falsa que já estava em jogo (o 19, o Recife) quase não sai.
2. **O conhecimento sobre o mundo acrescenta um efeito pequeno, mas real** (mundo-eco, +0,01 a +0,02, com intervalos acima de 0 no meio e no fundo). O exploratório do teste 13 ("fatos do mundo, não contas") estava em boa parte medindo coerência, e não conhecimento.
3. **A soma errada e plausível (71 em vez de 68) fica no lugar e não tem marca de falsa**, embora os modelos saibam a resposta. Nesses modelos, a verdade aritmética não mora na mesma direção que a verdade dos fatos.
4. **O detector vê o que o encaixe não vê só na camada do meio.** Para vigiar mensagens entre modelos, isso continua valendo, mas numa camada específica, e não para somas.

### Exploratório

- **d(novo) − d(eco) pareado:** contas +0,06 / +0,10 / +0,04, todos com intervalo acima de 0; mundo −0,02 / +0,01 / +0,07.
- **O detector do próprio Qwen** acerta 88–95% na conta-eco no meio e no fundo, e 55–58% nas somas.
