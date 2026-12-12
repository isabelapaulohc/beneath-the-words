# Síntese: o que a série "geometria platônica" mostrou até agora

*Escrita em 2026-12-12, depois do teste 14. Reúne só o que importa para a hipótese. Os detalhes de cada teste estão nos pré-registros.*

## A hipótese, em três afirmações

1. **Existe uma geometria comum.** Modelos diferentes, treinados separadamente, organizam os conceitos com o mesmo formato. Um mapa vira o outro só com um giro.
2. **Essa geometria vem do mundo.** Ela aparece com o aprendizado e guarda a forma das coisas: ciclos, opostos e o que é verdade.
3. **Ela tem limites.** Nem toda forma do mundo vira forma geométrica, e nem tudo que o modelo sabe passa pelo esqueleto comum.

---

## Afirmação 1: existe uma geometria comum (apoio forte)

### Teste 8: um giro basta ([preregistro-ponte.md](preregistro-ponte.md))
Compara o mapa de 500 palavras do Gemma (Google) com o do Qwen (Alibaba).
- **Giro:** só girando o mapa do Gemma, cada palavra cai em cima da mesma palavra no Qwen em **98–99%** dos casos. O acaso seria 0,2%.
- **Formato:** um giro rígido explica **91–94%** do que uma deformação livre explica. O formato é o mesmo.
- **Leitura:** o Qwen "lê" o estado do Gemma girado e repete a palavra certa em **98–99,6%** dos casos.
- **Sem giro nenhum:** as distâncias entre palavras se correlacionam em ρ ≈ 0,79 entre os dois modelos.
- **Já na entrada:** os vetores de palavras de entrada, antes de qualquer processamento, encaixam em 96,6%.

### Teste 12: a régua tem piso, e o encaixe cresce com o aprendizado ([preregistro-escada.md](preregistro-escada.md))
Usa uma terceira família de modelos (Pythia), em 6 tamanhos, de 70 milhões a 2,8 bilhões de parâmetros.
- **Piso:** um modelo **sem treino** não encaixa em nada (acerto 0–0,4%). A geometria comum vem do aprendizado, não da arquitetura nem da régua.
- **Cresce:** o encaixe aumenta com o tamanho do modelo, em 6 de 6 comparações, e **satura** a partir de cerca de 400 milhões de parâmetros. Gemma, camada do meio: 0,66 → 0,71 → 0,80 → 0,82 → 0,82 → 0,82.
- **Aparece cedo:** com 0,7% do treino, o encaixe já está em 0,65.
- **Terceira família:** o Pythia-2,8B tem "o mesmo formato" que o Gemma e o Qwen em todas as profundidades.
- **Exploratório, todas as camadas e todos os pares:** o encaixe é alto do começo ao fim. Só a **última camada do Gemma** cai (g de 0,81 a 0,86). Isso é próprio do Gemma, e não um fato geral.

**Em uma frase:** três famílias de modelos, de três empresas, chegam ao mesmo mapa, e chegam a ele aprendendo.

---

## Afirmação 2: a geometria guarda a forma do mundo (apoio, com nuances)

### Teste 13: a verdade encaixa melhor ([preregistro-verdade.md](preregistro-verdade.md))
Compara pares de frases que diferem em uma palavra ("A capital da França é Paris / Nairóbi"), em fatos que os dois modelos sabem.
- **Verdadeiras encaixam melhor** entre os modelos que as falsas, nas camadas do meio (+0,05) e do fundo (+0,11). Na camada rasa, não há diferença.
- **O eixo da verdade atravessa:** o detector de verdade do Qwen lê as frases do Gemma giradas com **98%** de acerto (meio) e **90%** (fundo). O giro foi aprendido só com frases neutras de livros, e o eixo da verdade veio junto.
- **Exploratório:** o efeito vem de fatos sobre o **mundo**. Nas capitais é enorme (+0,38 no fundo), e em animais e línguas também aparece. Em comparar números ("o maior entre 37 e 52") ele é **zero**. A geografia errada fica fora de lugar; a conta errada, não.

### Teste 4: os meses fecham o círculo ([preregistro-subespaco.md](preregistro-subespaco.md))
- Em inglês, os 12 meses formam um **círculo** nas 3 camadas principais, com dezembro encostando em janeiro. Em português, o círculo aparece na camada 20. Os números de controle nunca fecharam.
- É o primeiro caso, na série, em que **a forma do mundo aparece como forma geométrica**, com controle e pré-registro.
- Os **dias da semana** formam um polígono em ordem, mas a volta fica **aberta**. No teste 5 (línguas), a abertura caiu, de forma consistente, **na fronteira da semana de cada cultura**: domingo → segunda em quase todas as línguas, sexta → sábado em árabe e japonês. Isso é exploratório. O modelo parece guardar a semana como uma lista cortada pelo costume.

### Teste 7: opostos ficam perto, e não longe ([preregistro-distancia.md](preregistro-distancia.md))
- "Grande" e "pequeno" ficam **mais perto** um do outro do que o uso conjunto nos livros prevê. O efeito é forte e aparece em todas as 27 camadas.
- O teste 6 (sombras, resultado ainda não registrado em commit) mostra a mesma coisa nas direções: norte fica mais perto de sul do que de leste. O modelo arma os opostos como **pares colados**, e não como pontas de uma cruz.
- **Leitura:** opostos compartilham tudo menos um traço (tamanho, direção). No mapa, eles são vizinhos que diferem em uma dimensão.

**Em uma frase:** onde a geometria comum guarda algo do mundo, ela guarda **relações** (ciclo, oposição, verdade de fatos). Ela não guarda figuras ideais.

---

## Afirmação 3: os limites (o que não apareceu, e o que isso ensina)

| Teste | O que se procurava | O que se viu | O que ensina |
|---|---|---|---|
| 1, sólidos de Platão | grupos de conceitos como vértices de sólidos | nenhuma família passou | os conceitos se organizam por relações, não por figuras regulares |
| 2, toro × cilindro | dias/horas/meses como círculos combinados | tudo saiu como linha | a média sobre a frase esconde os círculos; eles estão num plano pequeno (visto no teste 4) |
| 3, ciclo da vida (v1 e v2) | nascimento → morte fechando a volta | inconclusivo (o controle falhou) | "morte" é sempre a vizinha mais próxima de "nascimento", mas pode ser porque as duas são eventos |
| 9, 10 e 11, a resposta atravessa? | o Qwen ler uma resposta que o Gemma calculou | inconclusivo 3 vezes: o método de leitura falha até dentro do próprio Qwen | **a ponte não perde nada** (Gemma girado = Qwen consigo mesmo); o que se perde fica **fora** das 100 direções do esqueleto comum |
| 14, verdade × crença | quando os dois erram, o mapa segue o mundo ou a crença? | inconclusivo: só 53 fatos que os dois erram (mínimo 80) | o Gemma sabe bem mais que o Qwen; os itens precisam ser escolhidos com os dois modelos |

---

## O quadro geral

```
            mundo                              modelos
  ciclos, opostos, fatos verdadeiros  →  esqueleto comum (~100 direções)
                                              │
              aprendizado cria  ──────────────┤  (sem treino: nada)
              cresce com o tamanho, satura ───┤  (~400M parâmetros)
              mesmo formato em 3 famílias ────┘  (Gemma, Qwen, Pythia)

  o que fica FORA do esqueleto: a resposta já calculada, a preparação de cada
  modelo para o próprio vocabulário (última camada do Gemma)
```

**A tese que os dados sustentam hoje:** modelos diferentes aprendem **o mesmo esqueleto geométrico**. Esse esqueleto guarda relações do mundo, como a ordem e o ciclo, a oposição e a verdade dos fatos, e o eixo que separa verdadeiro de falso passa de um modelo para outro por um simples giro. O que é próprio de cada modelo (a resposta pronta, a forma de falar) fica fora do esqueleto.

## A ligação com alinhamento

- **Régua universal:** se o eixo da verdade atravessa entre modelos (teste 13), dá para treinar um detector num modelo aberto e usá-lo em outro. Isso é útil para auditar modelos novos.
- **A pergunta que ficou aberta (teste 14):** esse detector lê **o mundo** ou **a crença** do modelo? Se ele lê a crença, serve para pegar mentiras, ou seja, o modelo dizendo o contrário do que "pensa". Se ele lê o mundo, o modelo sabe mais do que diz, que é o problema do conhecimento latente (ELK).
- **Pista já vista, não confirmatória:** no próprio Qwen, nos fatos que ele erra, o detector apontou para a verdade (60–63%), e não para a crença.
- **O teste do eco** (pré-registro "12: o eco do usuário", resultado ainda não registrado em commit) toca na bajulação: o modelo ajustado para conversar cedeu **menos** ao usuário errado que o modelo base.

## Se for continuar, o essencial

1. **Teste 14 refeito:** pontuar os dois modelos antes e escolher fatos que **os dois** erram. É a peça que falta para o alinhamento.
2. **Mais uma família grande:** Llama ou Mistral, para ver se o esqueleto é universal mesmo.
3. **Os círculos entre modelos:** o círculo dos meses do Gemma, girado, vira o círculo do Qwen? Isso juntaria as afirmações 1 e 2 num só teste.

---

### Nota sobre a numeração
Há dois "pré-registro 5" (o ciclo da vida v2 e as línguas) e dois "12" (a escada e o eco). Nesta síntese, "teste 5" é o das línguas, a v2 do ciclo da vida aparece junto com o teste 3, e "teste 12" é a escada.
