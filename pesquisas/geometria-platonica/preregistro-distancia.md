# Pré-registro 7: o que a distância quer dizer para o modelo? Uso compartilhado × oposição

*Escrito em 2026-12-10, depois do resultado do [teste 6](preregistro-sombras.md) e antes de qualquer medição deste teste no modelo.*

## De onde vem

No teste 6, a pré-condição de opostos falhou nas 12 combinações. Num octaedro, a razão o (distância entre opostos / distância entre vizinhos) vale cerca de 1,41. No Gemma, ficou entre **0,70 e 0,97**: norte fica mais perto de sul do que de leste. Uma leitura possível é que, para o modelo, a distância mede **o quanto duas palavras aparecem nos mesmos contextos**, e não o quanto elas se opõem.

**Não contam como evidência:**
- o teste 6, que sugeriu a pergunta, e cujas direções entram só como referência;
- o fato, já conhecido em vetores estáticos (word2vec, GloVe), de que antônimos ficam próximos.

A pergunta nova é se o fluxo residual mantém esse padrão ou separa os opostos ao longo das camadas.

## Hipóteses

- **H7 (uso):** quanto mais duas palavras compartilham contextos num corpus externo, mais perto ficam no modelo. Com o uso controlado, ser oposto não afasta.
- **H7' (oposição):** com o uso controlado, os opostos ficam mais longe que os outros pares.
- **H7a (generalização):** o < 1 também em famílias de palavras que não foram usadas no teste 6.
- **H0:** resultado indefinido.

## Material

- **Modelo:** Gemma 2 2B base, float32.
- **Frases:** as 20 frases por língua de `FRASES` em [subespaco.py](subespaco.py).
- **Centroide:** a média do fluxo residual nos tokens da palavra, depois a média nas 20 frases. Antes de medir distâncias, subtrai-se a média das 40 palavras em cada camada.
- **Palavras:** 5 famílias × 4 pares de opostos. Nenhuma aparece no teste 6.

| Família | Português | Inglês |
|---|---|---|
| qualidades | grande/pequeno, forte/fraco, rico/pobre, sábio/tolo | big/small, strong/weak, rich/poor, wise/foolish |
| ações | abrir/fechar, chegar/partir, dar/tomar, subir/cair | open/close, arrive/depart, give/take, rise/fall |
| emoções | alegria/tristeza, amor/ódio, coragem/medo, calma/raiva | joy/sorrow, love/hate, courage/fear, calm/anger |
| tempo | dia/noite, verão/inverno, início/fim, vida/morte | day/night, summer/winter, beginning/end, life/death |
| pessoas | pai/mãe, irmão/irmã, rei/rainha, homem/mulher | father/mother, brother/sister, king/queen, man/woman |

- **Pares:** os 780 pares entre as 40 palavras: 20 opostos, 120 vizinhos (mesma família, não opostos) e 640 de famílias diferentes.
- **Leituras frágeis:** *close* ("perto"), *calm* (também adjetivo), *fall* ("outono", na família de *summer*/*winter*) e *tomar* (tem muitos sentidos).
- **Trocas feitas antes de medir, com base só em contagens no corpus:**
  - *wet*, *exit*, *sell*, *win* e *sadness* tinham menos de 100 ocorrências e foram trocadas;
  - past/future virou life/death, por afinidade com o tema do ciclo da vida.
- **Corpus externo, só em inglês:** 42 livros do Projeto Gutenberg, cerca de 4,1 milhões de palavras, listados em [corpus-gutenberg.tsv](corpus-gutenberg.tsv). Os livros foram escolhidos pelo tema da pesquisa: Platão, os pitagóricos, geometria, dimensões, cosmos, mitos, máquinas e mentes.
  - Usa-se o texto entre `*** START` e `*** END`.
  - Os arquivos ficam em `dados/gutenberg/`, fora do git.
  - Três títulos da lista (Euclides, Manning e Poincaré) não têm versão em texto simples e ficaram de fora.
- **Viés conhecido:** é texto antigo. A Bíblia King James é uma fração grande dele, e vários livros tratam a oposição como tema (o *Fédon*, por exemplo). Isso pode aproximar os opostos na medida de uso.
- **Português:** não há corpus, então a regressão é feita só em inglês. Em português, mede-se só H7a.

## Medidas

1. **Distância no modelo:** d = 1 − cos entre centroides, nas camadas 6, 13 e 20.
2. **Uso compartilhado S:** contagens de palavras numa janela de ±5 no corpus, em minúsculas, convertidas em PPMI. S é o cosseno entre os vetores PPMI. Palavras com menos de 100 ocorrências saem do teste junto com o oposto, e isso é relatado.
3. **Regressão, em inglês:** d = β₀ + β_S·S + β_O·O + β_F·F.
   - O = par oposto (0 ou 1);
   - F = mesma família (0 ou 1);
   - S padronizado.
4. **Incerteza da regressão:** bootstrap sobre os 20 pares de opostos, com reposição, mantendo os dois membros juntos. São 2000 reamostragens, com intervalos de 99%.
5. **H7a:** o = distância média entre opostos / distância média entre vizinhos, juntando as famílias. O bootstrap é sobre as 20 frases.

## Regra de decisão

Para cada camada principal, em inglês, β_S < 0 e β_O > 0 querem dizer que o intervalo de 99% fica inteiro do lado indicado:

| β_S < 0 | β_O > 0 | Rótulo |
|---|---|---|
| sim | não | **uso** |
| sim | sim | **uso e oposição** |
| não | sim | **oposição** |
| não | não | **indefinido** |

- **H7 recebe apoio:** "uso" em pelo menos 2 das 3 camadas principais, e nenhuma camada principal com "oposição" ou "uso e oposição".
- **H7' recebe apoio:** a mesma regra, trocando "uso" por "oposição".
- **H7a recebe apoio** numa língua se o intervalo de o ficar inteiro abaixo de 1 em pelo menos 2 das 3 camadas principais.
- **Exploratório:**
  - se β_O cresce com a profundidade;
  - os resultados família por família;
  - as direções do teste 6;
  - um mapa em 2D das 40 palavras, sem eixos com nome.

## Antes de medir o modelo

**Checagem do corpus.** Relatam-se S médio dos opostos, dos vizinhos e dos pares de famílias diferentes, também livro a livro. Se os três grupos forem indistinguíveis, o teste para aí.

**Validação com dados artificiais.** Os centroides são simulados em 2304 dimensões, a partir dos S reais, com ruído de palavra e de frase:

| Mundo artificial | Deve sair como |
|---|---|
| d depende só de S | uso |
| d depende de S, e opostos são empurrados para longe | uso e oposição |
| d depende só da oposição | oposição |
| palavras ao acaso | indefinido |

**Critério:** pelo menos 90% de acerto, e nenhum mundo com oposição lido como "uso". Se o método falhar, a regra muda numa emenda, antes de olhar o modelo.

## O que o resultado não decide

- **Uso:** a distância do modelo quer dizer "aparece nos mesmos lugares". As formas que esperávamos nos testes anteriores podem estar lá numa métrica que não é a nossa, e a oposição estaria numa direção, não numa distância.
- **Oposição:** o modelo tem uma geometria de opostos parecida com a nossa, e o o < 1 do teste 6 seria uma particularidade das direções.
- **Uso e oposição:** a pergunta seguinte é o peso de cada um ao longo das camadas.
- **Indefinido:** livros antigos podem ser uma régua distante demais do treino do Gemma. O passo seguinte seria um corpus contemporâneo.

## Emenda 1 (2026-12-10, antes de calcular S e antes de medir o modelo)

Duas escolhas que o texto deixava em aberto, fixadas ao escrever [distancia.py](distancia.py):

- **Contextos do PPMI:** só entram como contexto as palavras com pelo menos 100 ocorrências no corpus, o mesmo limite usado para as palavras do teste. Contextos raros dariam PMI alto por acaso e afogariam o cosseno em ruído. O PPMI é o simples, sem suavização: PMI = log(n(w,c) · N / (10 · n(w) · n(c))), cortado em 0.
- **"Indistinguíveis" na checagem do corpus:** o bootstrap sobre os pares (2000 reamostragens, 99%) dá intervalos para S(opostos) − S(famílias diferentes) e S(vizinhos) − S(famílias diferentes). Os grupos são indistinguíveis se os dois intervalos contêm 0, e nesse caso o teste para.
- **F nos opostos:** opostos são da mesma família, então têm F = 1 e O = 1. Assim, β_O mede o que a oposição acrescenta além de pertencer à mesma família.

## Resultado (2026-12-10)

Checagem do corpus e validação passaram antes de medir o modelo ([execucao-distancia-corpus.log](execucao-distancia-corpus.log), [validacao-distancia.txt](validacao-distancia.txt)):

- **Corpus:** S médio de 0,279 para opostos, 0,200 para vizinhos e 0,161 para famílias diferentes. Opostos − famílias diferentes = +0,118 [0,046; 0,197]. Opostos têm o maior S em 41 dos 42 livros.
- **Validação:** 144/144 acertos, nenhum mundo com oposição lido como "uso". No mundo de só uso, o fica entre 0,91 e 0,96 e β_O entre −0,02 e −0,05.

No modelo ([execucao-distancia.log](execucao-distancia.log), [resultado-distancia.json](resultado-distancia.json)):

| Camada | β_S | β_O | Rótulo | o (en) | o (pt) |
|---|---|---|---|---|---|
| 6 | −0,022 [−0,053; −0,004] | −0,264 [−0,389; −0,140] | uso | 0,67 [0,66; 0,67] | 0,74 [0,73; 0,75] |
| 13 | −0,027 [−0,070; −0,002] | −0,245 [−0,392; −0,097] | uso | 0,67 [0,66; 0,67] | 0,72 [0,71; 0,73] |
| 20 | −0,017 [−0,054; +0,003] | −0,287 [−0,441; −0,136] | indefinido | 0,66 [0,65; 0,67] | 0,69 [0,68; 0,71] |

- **H7 (uso): apoio**, pela regra.
- **H7' (oposição): sem apoio.**
- **H7a: apoio nas duas línguas.**

**Leitura.** A regra só procurava β_O > 0 e não previa o efeito mais forte: **β_O é negativo e grande**. Os opostos ficam mais perto do que o uso no corpus prevê, entre −0,23 e −0,30 em todas as 27 camadas, sem tendência com a profundidade. Isso é 5 a 10 vezes o β_O que o uso sozinho produz nos dados artificiais. Já β_S é fraco, e na camada 20 o intervalo cruza 0. O teste não distingue duas explicações:

- (a) os livros antigos são uma régua de uso distante do treino do Gemma;
- (b) o modelo aproxima opostos por eles compartilharem tudo menos um traço.

**Exploratório, família por família:** "pessoas" tem o perto de 0,5, e "emoções" fica entre 0,83 e 0,88.

**Consequência para os próximos testes:** a distância 1 − cos não representa oposição como afastamento. A pergunta das projeções deve ser feita nas direções (a − b) e na distância residual depois de tirar o uso. Um corpus contemporâneo separaria (a) de (b).
