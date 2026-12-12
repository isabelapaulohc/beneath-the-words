# Pré-registro: a geometria interna de um modelo de linguagem usa sólidos de Platão?

*Escrito em 2026-12-09, antes de qualquer medição deste teste.*

## Hipótese

**H1.** Quando um modelo de linguagem representa um grupo de conceitos aparentados, os pontos que ele usa se arranjam como os vértices de um sólido de Platão (tetraedro, octaedro, cubo, icosaedro ou dodecaedro).

**H0.** Os arranjos não se parecem com sólidos de Platão mais do que grupos de palavras sem relação se parecem.

## Por que o teste precisa de cuidado

- **Ruído também parece tetraedro.** Em espaços com muitas dimensões, pontos sorteados ao acaso ficam quase à mesma distância uns dos outros, como os vértices de um simplex regular (a generalização do tetraedro). Por isso, nenhuma forma conta como achado se grupos sorteados ao acaso também a mostram.
- **Todas as formas competem em pé de igualdade.** Cada sólido de Platão concorre com outras formas que têm o mesmo número de vértices: polígono regular (círculo), simplex regular (o padrão do ruído) e pontos igualmente espaçados numa linha. Se outra forma se ajustar melhor, H1 não ganha.
- **Sem escolher depois.** As famílias de palavras, as camadas principais e os limites estão fixados aqui. Resultados de outras camadas são relatados como exploratórios.

## Material

- **Modelo:** Gemma 2 2B (base), pesos públicos, em precisão float32.
- **Representação:** o vetor do fluxo residual (2304 dimensões) no último token da palavra, dentro da frase fixa `Pense em: {palavra}`.
- **Famílias**, cada uma com o número de vértices de um sólido:

| Vértices | Sólido | Família (definida antes de medir) |
|---|---|---|
| 4 | tetraedro | primavera, verão, outono, inverno |
| 6 | octaedro | norte, sul, leste, oeste, cima, baixo |
| 8 | cubo | Mercúrio, Vênus, Terra, Marte, Júpiter, Saturno, Urano, Netuno |
| 12 | icosaedro | janeiro … dezembro |
| 20 | dodecaedro | um, dois, … vinte |

- **Nulo:** 2000 grupos por tamanho, sorteados entre cerca de 300 substantivos comuns do português que não pertencem a nenhuma família. Os grupos passam pelo mesmo cálculo das famílias.

## Medida de forma

Para um conjunto de k pontos:

1. Centralizar no centroide e escalar.
2. **Espectro:** a fração da variância em cada eixo principal. Um sólido de Platão tem (1/3, 1/3, 1/3, 0, …), um polígono (1/2, 1/2, 0, …), um simplex (1/(k−1), …) e uma linha (1, 0, …).
3. **Distâncias:** todas as distâncias entre pares, divididas pela média quadrática e ordenadas.
4. **Desajuste com uma forma ideal:** soma das diferenças absolutas dos espectros mais a diferença absoluta média das distâncias ordenadas. Zero é encaixe perfeito. A medida não depende da ordem dos pontos.

## Regra de decisão

- **Camadas principais:** 6, 13 e 20, de 26. As demais camadas são exploratórias.
- **Apoio a H1 numa família** exige as três coisas numa camada principal:
  1. o sólido de Platão tem o menor desajuste entre as formas candidatas;
  2. o desajuste da família com o sólido é menor que o de pelo menos 99,7% dos grupos sorteados (p < 0,003, correção de Bonferroni para 5 famílias × 3 camadas);
  3. o desajuste com o sólido é menor que 0,5.
- **H1 recebe apoio geral** só se pelo menos 3 das 4 famílias informativas (direções, planetas, meses, números) passarem. As estações ficam fora da contagem; ver a emenda abaixo.
- O mesmo critério vale para as outras formas, para relatar o que aparece no lugar.

## O que o resultado não decide

- Um resultado negativo não prova que não exista geometria nenhuma. Prova só que essas famílias, nessa frase e nesse modelo, não formam sólidos de Platão no espaço do fluxo residual.
- Um resultado positivo também teria de se repetir com outras frases, outro modelo e outras famílias.

## Emenda 1, ainda antes de medir o modelo (2026-12-09)

Testei o método com formas sintéticas, sem usar o modelo:

| Conjunto testado | k = 4 | 6 | 8 | 12 | 20 |
|---|---|---|---|---|---|
| Ruído puro em 2304 dimensões: desajuste com o sólido | 0,05 | 0,88 | 1,26 | 1,62 | 1,88 |
| Ruído puro: desajuste com o simplex | 0,05 | 0,06 | 0,06 | 0,07 | 0,09 |
| Sólido escondido em 2304 dimensões com ruído: desajuste com o sólido | 0,02 | 0,41 | 0,29 | 0,33 | 0,44 |

- **O método acha sólidos de verdade.** Um sólido escondido em 2304 dimensões, com ruído de tamanho parecido com o dele, fica abaixo do limite de 0,5 e vence as outras formas.
- **O tetraedro é indistinguível de ruído.** Quatro pontos ao acaso em muitas dimensões já formam um tetraedro quase regular, porque um tetraedro regular é o simplex regular de 4 pontos. A família das estações, portanto, não pode apoiar H1. Ela é medida e relatada, mas fica fora da contagem.
