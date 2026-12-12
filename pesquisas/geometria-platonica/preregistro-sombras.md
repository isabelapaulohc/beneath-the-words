# Pré-registro 6: sólidos ou sombras? As direções formam um octaedro inteiro ou a sombra dele?

*Escrito em 2026-12-10, depois do resultado do [teste dos sólidos](preregistro.md) e antes de qualquer medição deste teste no modelo.*

## De onde vem este teste

A pergunta nasceu do Cubo de Metatron, que se tira da Flor da Vida. Os sólidos de Platão "aparecem" nele como **projeções planas**. O cubo, visto pela diagonal, vira um hexágono com um ponto no centro: dois vértices diferentes caem no mesmo lugar. Uma projeção perde uma dimensão, e sólidos diferentes podem ter a mesma sombra.

A medida do teste 1 compara o espectro com (1/3, 1/3, 1/3). Por isso ela não reconheceria um sólido guardado **como sombra**: veria um polígono, ou um simplex. Este teste pergunta diretamente se uma família tem as três dimensões de um sólido ou se uma delas foi achatada ou entortada.

**A família escolhida é a das direções**, porque é a única do teste 1 em que cada eixo do sólido tem nome:

- norte–sul e leste–oeste formam o plano da **bússola**;
- cima–baixo é a **terceira dimensão**.

Se o modelo guarda as direções como uma bússola, cima e baixo não têm onde ficar.

**O que já se sabe e não conta como evidência.** No teste 1, com a frase "Pense em: {}", as direções tiveram o octaedro como melhor forma na camada 20 (desajuste 0,525, logo acima do limite de 0,5). Os três primeiros valores do espectro foram 0,328, 0,300 e 0,179: o terceiro eixo é mais fraco que os dois primeiros. Esse padrão sugeriu a pergunta e, por isso, não pode respondê-la. O teste 1 não guardou nenhuma medida dos eixos com nome. Elas nunca foram calculadas, nem olhadas.

## Hipótese

**H6 (sombra).** Nas direções cardeais, o eixo cima–baixo **não** é uma terceira dimensão igual às outras duas. Ou ele é mais curto (**sombra achatada**), ou não é perpendicular ao plano da bússola (**sombra oblíqua**). A sombra oblíqua tem uma previsão específica: cima alinhado com norte, como nos mapas.

**H6' (sólido).** Os três eixos têm comprimentos parecidos e são perpendiculares entre si, como num octaedro.

**H0.** Nenhum dos dois padrões aparece com clareza (resultado indefinido).

## Material

- **Modelo:** Gemma 2 2B base, float32, o mesmo dos testes anteriores.
- **Famílias**, nas duas línguas:

| Família | Português | Inglês | Papel |
|---|---|---|---|
| cardeal | norte, sul, leste, oeste, cima, baixo | north, south, east, west, up, down | teste |
| corporal | frente, trás, esquerda, direita, cima, baixo | front, back, left, right, up, down | comparação |
| opostos | quente/frio, claro/escuro, cheio/vazio, rápido/lento, alto/baixo, novo/velho | hot/cold, light/dark, full/empty, fast/slow, tall/short, new/old | referência do tamanho típico de um eixo de opostos (exploratório) |

- **Frases:** as mesmas 20 frases por língua do pré-registro 4 (`FRASES` em [subespaco.py](subespaco.py)). A primeira frase em português, "Pense em: {}", é a do teste 1. Ela entra como 1 de 20, e um resultado exploratório sem ela também é relatado.
- **Representação:** a média do fluxo residual nos tokens da palavra, em cada frase, do mesmo jeito que no pré-registro 4. O **centroide** de uma palavra é a média dela nas 20 frases.
- **A família corporal** responde a uma pergunta à parte: as direções relativas ao corpo, que não têm uma "bússola" privilegiada, são mais "sólidas" que as cardeais? Em inglês, *back* e *right* têm outros sentidos (costas, certo). Isso pode alongar esses eixos, e a leitura em inglês dessa família fica marcada como mais frágil.

## Medida

Em cada camada, para a família cardeal, com os centroides:

1. **Três eixos com nome:** NS = norte − sul, LO = leste − oeste, CB = cima − baixo. Na família corporal: FT = frente − trás, ED = esquerda − direita, CB = cima − baixo.
2. **Achatamento:** r = |CB| / média(|NS|, |LO|). Num octaedro, r = 1. Numa sombra achatada, r fica bem abaixo de 1.
3. **Perpendicularidade:** os cossenos entre os eixos, cos(CB, NS), cos(CB, LO) e cos(NS, LO). Num octaedro, os três são 0.
4. **Incerteza:** bootstrap sobre as 20 frases, com 2000 reamostragens com reposição. Cada reamostragem recalcula os centroides, r e os cossenos. Usam-se intervalos de 99%, porque são 2 famílias × 2 línguas × 3 camadas = 12 decisões.

Usar diferenças entre palavras torna a medida indiferente à posição do conjunto. A razão r a torna indiferente à escala de cada camada.

## Regra de decisão

Para cada família, língua e camada principal (6, 13 e 20), o resultado é dado abaixo. A pré-condição de estrutura de opostos, acrescentada na Emenda 1, vem antes de todos os rótulos.

- **Sombra achatada** se o limite superior do intervalo de r ficar abaixo de 0,75.
- **Sombra oblíqua** se o limite inferior do intervalo de |cos(CB, NS)| ou de |cos(CB, LO)| ficar acima de 0,34 (ângulo fora de 70°–110°). O sinal e o eixo são relatados, e "cima com norte" significa cos(CB, NS) > 0.
- **Sólido** se o intervalo de r inteiro ficar entre 0,75 e 1,33 **e** os três |cos| tiverem limite superior abaixo de 0,34.
- **Indefinido** em qualquer outro caso. Isso inclui CB mais *longo* que os outros dois (r acima de 1,33), que é relatado à parte.

Uma camada pode ser sombra achatada e sombra oblíqua ao mesmo tempo.

**Pré-condição da bússola:** se |cos(NS, LO)| tiver limite inferior acima de 0,34, os dois eixos horizontais não formam um plano limpo. A camada fica marcada, e a leitura dela, mais fraca.

- **H6 recebe apoio** se a família cardeal sair como sombra, achatada ou oblíqua, em pelo menos 2 das 3 camadas principais em pelo menos uma língua, **e** em nenhuma camada principal dessa língua sair como sólido.
- **H6' recebe apoio** com a mesma regra, trocando sombra por sólido.
- **A comparação corporal** é relatada com a mesma classificação. A pergunta "a corporal é mais sólida que a cardeal?" é respondida pela diferença de r entre as duas famílias, com intervalo de bootstrap, nas camadas principais.
- As demais camadas e a família dos opostos são exploratórias.

## Validação com formas artificiais, antes de medir o modelo

Antes de qualquer medição no modelo, o método é testado em octaedros artificiais em 2304 dimensões. Cada palavra tem ruído próprio, e cada frase tem um deslocamento próprio, como no pré-registro 4. Os casos são:

| Caso artificial | Deve sair como |
|---|---|
| octaedro inteiro | sólido |
| CB com 0,4 do comprimento | sombra achatada |
| CB girado 45° na direção de NS | sombra oblíqua |
| CB com comprimento zero (cima e baixo no mesmo ponto) | sombra achatada |
| seis palavras ao acaso | indefinido |

**Critério:** pelo menos 90% de acerto, e **nenhum** caso de sombra lido como sólido. Se o método falhar, os limites podem mudar **antes** de olhar o modelo, numa emenda.

## Emenda 1, antes de medir o modelo (2026-12-10)

Comando: `python sombras.py sintetico`. Saída em [validacao-sombras.txt](validacao-sombras.txt). São 5 casos × 3 níveis de ruído de palavra × 2 de ruído de frase × 5 repetições = 150 rodadas. Nenhum dado do modelo foi usado.

1. **A regra original falhou nas palavras ao acaso.** Acertou 120 de 150. As 30 rodadas com seis palavras ao acaso saíram como **sólido**. Em 2304 dimensões, três diferenças quaisquer entre palavras já têm comprimentos parecidos e são quase perpendiculares. É o mesmo efeito que tornou o tetraedro indistinguível de ruído no teste 1. Nenhuma sombra foi lida como sólido.
2. **Correção: uma pré-condição de estrutura de opostos.** Num octaedro, cada palavra fica mais longe do seu oposto do que das vizinhas. Mede-se o = média(|NS|, |LO|) / distância média entre palavras vizinhas da bússola (norte–leste, norte–oeste, sul–leste, sul–oeste). O valor é √2 ≈ 1,41 num octaedro e 1 em palavras ao acaso. **Se o limite inferior do intervalo de o não passar de 1,1, a camada sai como "indefinido (sem estrutura de opostos)"**, e nenhum dos outros rótulos é dado.
3. **Com a correção, a regra acertou 150 de 150**, e nenhuma sombra foi lida como sólido. Nas palavras ao acaso, o ficou entre 0,99 e 1,00. Nos octaedros, ficou entre 1,21 e 1,38. O valor mais baixo foi o do ruído de palavra mais alto.

**Duas observações da validação que valem para a leitura do resultado:**
- **O ruído próprio de cada palavra puxa r em direção a 1.** Um CB com 0,4 do comprimento foi lido como r = 0,67 com o ruído mais alto. O bootstrap sobre as frases não captura esse ruído, porque ele se repete em todas as frases. Por isso, a regra tende a errar para o lado de *não* ver sombra, nunca para o de ver sombra onde não há.
- **Risco previsto para o modelo:** em modelos de linguagem, antônimos costumam ficar *próximos*, porque aparecem nos mesmos contextos. Se norte e sul ficarem mais perto um do outro do que de leste e oeste, a pré-condição falha e o resultado é "sem estrutura de opostos". Isso não seria um defeito do teste. Seria um achado: a bússola do modelo não teria a forma de uma cruz.

## O que o resultado não decide

- **Se der sombra:** o modelo guarda as direções cardeais com uma dimensão a menos ou entortada. Isso não diz que nenhuma família forma sólido inteiro. Diz que esta, nesta representação, é uma projeção. Uma sombra oblíqua com cima junto a norte sugeriria que os mapas, onde o norte fica em cima, moldaram a geometria.
- **Se der sólido:** o octaedro está lá com as três dimensões. O fracasso do teste 1 viria então da medida de forma, que é exigente com distâncias exatas, e não da ausência do sólido. Na distinção de You et al. (2026), seria estrutura presente e geometria exata ausente.
- **Se der indefinido:** a medida por eixos com nome não separa as duas leituras com 20 frases. Pode ser preciso usar mais frases ou outro modelo.
- **Diferenças entre as línguas** são um achado à parte, como no pré-registro 4.

## Resultado (2026-12-10, depois do commit 89f871d)

**Nem H6 (sombra) nem H6' (sólido) receberam apoio.** Todas as 12 decisões principais saíram como **"indefinido (sem estrutura de opostos)"**: 2 famílias × 2 línguas × 3 camadas. Aconteceu o risco previsto na Emenda 1.

| Família | Língua | o (camadas 6 · 13 · 20) | r (6 · 13 · 20) |
|---|---|---|---|
| cardeal | português | 0,90 · 0,88 · 0,86 | 1,04 · 1,01 · 1,09 |
| cardeal | inglês | 0,81 · 0,84 · 0,81 | 1,00 · 1,03 · 1,06 |
| corporal | português | 0,79 · 0,80 · 0,70 | 1,13 · 1,08 · 1,34 |
| corporal | inglês | 0,94 · 0,97 · 0,77 | 0,66 · 0,64 · 0,81 |

Um octaedro teria o ≈ 1,41, e palavras ao acaso teriam 1.

**Leitura.**
- **Os opostos ficam mais perto um do outro do que das vizinhas.** Em todas as 27 camadas, nas duas famílias e nas duas línguas, o ficou abaixo de 1 (entre 0,70 e 0,97). Norte fica mais perto de sul do que de leste. O modelo não arma as direções como uma cruz, com cada palavra na ponta oposta à do seu contrário. Ele as arma como **três pares colados**: cada eixo é um par de pontos vizinhos. A pergunta "sólido ou sombra" pressupunha a cruz, então não se aplica a esta geometria.
- **Os pares têm tamanhos parecidos e são quase perpendiculares** (r perto de 1; |cos| até 0,24). Como a validação mostrou, isso é o que palavras quaisquer já fazem em 2304 dimensões, e não conta como sinal.
- **Exploratório: em inglês, cima–baixo aparece um pouco alinhado com norte–sul** (cos +0,14 a +0,24 nas camadas principais). É a direção da "sombra oblíqua" com cima junto a norte, mas fraca demais para a regra (o limite era 0,34), e veio sem estrutura de opostos.
- **Exploratório: a família corporal em inglês tem cima–baixo mais curto** (r 0,64 a 0,81). O pré-registro já avisava que *back* e *right* têm outros sentidos e podem alongar seus eixos. Em português, sem essa ambiguidade, acontece o contrário (r 1,08 a 1,34). A diferença entre as línguas é mais provável que venha da ambiguidade do que de uma sombra.
- **Exploratório: tirar a frase do teste 1 não muda nada** (r sem ela: 1,05 · 1,01 · 1,08 nas direções cardeais em português).
- **Exploratório: os eixos cardeais não são mais curtos que outros opostos em português.** Em inglês são menores: north–south, east–west e up–down ficam em 41 a 46 na camada 13, contra 63 a 79 nos outros seis pares de opostos. Em inglês, as direções formam um grupo mais apertado que os outros opostos.

**O que fica para um próximo teste.** A forma que apareceu é a de "pares colados", e não a de um sólido. Uma pergunta natural é se os **pontos médios** de cada par (o "conceito do eixo", como a vertical ou o eixo norte–sul) é que formam uma figura. Isso seria um teste novo, com pré-registro próprio.
