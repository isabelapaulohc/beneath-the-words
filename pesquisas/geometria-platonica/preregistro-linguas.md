# Pré-registro 5: a língua molda a geometria? Nomes de contagem × nomes próprios

*Escrito em 2026-12-09, depois do resultado do [pré-registro 4](preregistro-subespaco.md) e antes de qualquer medição deste teste nas línguas novas.*

## De onde vem este teste

No pré-registro 4, os **meses** fecharam o círculo em português e em inglês. Os **dias** não fecharam: em português comportaram-se como os números de 1 a 7, e em inglês quase fecharam. Depois de ver esses dados, levantei uma hipótese: em português, os dias **são** números (segunda, terça, quarta, quinta, sexta-feira), e o modelo os trataria como uma contagem, que não dá a volta. Como a hipótese nasceu desses dados, o português e o inglês entram aqui só como **referência** e ficam fora da decisão.

## Hipótese

**H5.** Quando o nome de um ciclo do mundo é uma **contagem** (segundo dia, mês um), o modelo representa esse ciclo como uma linha aberta. Quando o nome é **próprio** (deuses, astros, nomes latinos), representa como círculo. O mesmo ciclo do mundo muda de forma conforme a palavra usada para ele.

**H0.** O tipo de nome não muda a abertura da volta.

## O desenho

| Língua | Dias | Tipo | Meses | Tipo |
|---|---|---|---|---|
| espanhol | lunes … domingo | próprio | enero … diciembre | próprio |
| francês | lundi … dimanche | próprio | janvier … décembre | próprio |
| alemão | Montag … Sonntag | próprio | Januar … Dezember | próprio |
| **japonês** | 月曜日 (lua) … 日曜日 (sol) | **próprio** | 一月 (mês um) … 十二月 | **contagem** |
| grego | Δευτέρα (segunda) … Κυριακή | contagem | Ιανουάριος … | próprio |
| hebraico | יום שני (dia dois) … יום ראשון (dia um) | contagem | ינואר … | próprio |
| árabe | الاثنين (o dois) … الأحد (o um) | contagem | يناير … | próprio |
| **chinês** | 星期一 (semana um) … 星期日 | **contagem** | 一月 (mês um) … 十二月 | **contagem** |
| *português (ref.)* | segunda-feira … domingo | contagem | janeiro … | próprio |
| *inglês (ref.)* | Monday … Sunday | próprio | January … | próprio |

Notas: nas línguas de contagem, sábado e o dia de descanso costumam ter nome próprio (Σάββατο, שבת, الجمعة). A classificação vale para a maioria dos nomes. O galego foi descartado: no uso comum ele usa *luns, martes*, nomes de astros.

**O contraste mais forte é o japonês:** na mesma língua, os dias têm nome próprio e os meses são contados. Isso controla a explicação alternativa mais séria, a de que o modelo conhece pior o grego, o hebraico e o árabe do que o espanhol, e de que um conhecimento fraco também "quebraria" o círculo.

## Material e medida

- **Modelo:** Gemma 2 2B base, float32, sem a camada de saída, como nos testes 2 e 4.
- **Frases:** 10 por língua, equivalentes entre as línguas, sem números escritos (`FRASES` em [linguas.py](linguas.py)).
- **Representação:** a média do fluxo residual nos tokens da palavra. O centroide é a média nas 10 frases.
- **Medidas**, para cada língua, família e camada:
  - **F e plano:** o plano, entre os formados por duas das 5 direções principais, onde as palavras mais formam um polígono em ordem (o mesmo F do pré-registro 4).
  - **G, a abertura:** nesse plano, o maior intervalo entre palavras vizinhas, contando também a volta da última para a primeira, dividido pela mediana dos intervalos. Num círculo, G ≈ 1. Numa linha, G é grande, porque a volta fica aberta. G não depende de onde a semana "começa".
  - **Ordem:** o maior valor entre ρ circular e ρ linear das distâncias nas 5 direções. Serve para saber se o modelo conhece a sequência.
  - **Onde:** depois de qual palavra fica o maior intervalo. É exploratório.
- **Pontuação de uma família:** a média de G e da ordem nas camadas 6, 13 e 20.

## Regra de decisão

- **Filtro (antes de comparar):** uma língua só entra na comparação se a ordem média dos dias for ≥ 0,4. Abaixo disso, o modelo não conhece a sequência naquela língua, e a abertura não teria sentido. O filtro não favorece nenhum lado, porque tanto a linha quanto o círculo têm ordem.
- **(a) Teste de grupo dos dias:** G médio dos dias, contagem {grego, hebraico, árabe, chinês} > próprio {espanhol, francês, alemão, japonês}. Mann-Whitney exato, unilateral, p ≤ 0,05. Com 4 × 4, isso exige no máximo uma inversão.
- **(b) Contraste japonês:** G dos meses (contados) > G dos dias (nome próprio) nas **três** camadas principais. Os dois precisam passar no filtro de ordem.
- **H5 recebe apoio** se (a) **e** (b) passarem.
- **Inconclusivo** se o filtro deixar menos de 3 línguas em algum grupo, ou se o japonês não passar no filtro.
- **Exploratório:** os meses chineses (contados) contra os meses com nome próprio; os dias chineses contra os japoneses; onde fica a abertura; as referências português e inglês.

## O que o resultado não decide

- Um resultado positivo mostra que, **neste modelo**, a forma do nome influencia a forma geométrica. Não mostra que o mesmo vale para falantes humanos, embora converse com a velha discussão sobre língua e pensamento (Sapir-Whorf).
- Para a *Platonic Representation Hypothesis*, um resultado positivo seria uma ressalva: o modelo não copia só a forma do mundo, copia também **a forma como a língua descreve o mundo**. As duas "sombras" da caverna não são neutras.
- Um resultado negativo não refuta a hipótese de forma geral. Num modelo de 2B, línguas menos representadas podem não ter geometria suficiente.

## Emenda 1, antes de medir o modelo (2026-12-09)

Validação em formas artificiais (`python linguas.py sintetico`; saída em [validacao-linguas.txt](validacao-linguas.txt)), com 10 frases, ruído de palavra e ruído de frase:

- **G separa as formas:** círculos com G mediano de 1,05 a 1,25; retas de 3,9 a 8,2; ferraduras (retas curvas) de 1,7 a 2,7.
- **Pontos ao acaso** têm G de cerca de 1,7, mas ordem de cerca de 0,1, e o filtro de ordem os exclui.
- **Teste de grupo** (4 × 4 línguas, 3 camadas, ruído alto, 200 simulações): detecta retas contra círculos em 100% das vezes, ferraduras contra círculos em 100%, e dá falso positivo (círculos contra círculos) em 3%.

## Resultado (2026-12-09, depois do commit 3c0251f)

**H5 não recebeu apoio.**
- **(a) Inconclusivo:** o hebraico (ordem 0,21) e o árabe (0,39) não passaram no filtro de ordem. Sobraram só duas línguas de contagem (grego e chinês), e o teste de grupo não foi feito.
- **(b) Falhou:** no japonês, os meses (contados) ficaram mais abertos que os dias (nome próprio) nas camadas 6 e 13 (2,45 contra 2,22; 3,28 contra 3,15), mas não na 20 (2,74 contra 3,51). A regra exigia as três.

| Língua | Dias: tipo | G | ordem | abertura depois de | Meses: tipo | G |
|---|---|---|---|---|---|---|
| espanhol | próprio | 2,12 | 0,75 | domingo (→ segunda) | próprio | 2,83 |
| francês | próprio | 1,93 | 0,73 | domingo | próprio | 5,56 |
| alemão | próprio | 3,32 | 0,61 | domingo | próprio | 4,09 |
| japonês | próprio | 2,96 | 0,55 | sexta (→ sábado) | contagem | 2,82 |
| grego | contagem | 2,33 | 0,61 | sábado (→ domingo) | próprio | 2,60 |
| hebraico | contagem | 1,57 | *0,21* | varia | próprio | 2,27 |
| árabe | contagem | 2,07 | *0,39* | sexta | próprio | 3,02 |
| chinês | contagem | 2,81 | 0,78 | domingo | contagem | 4,18 |
| *português (ref.)* | contagem | 4,97 | 0,62 | domingo | próprio | 4,05 |
| *inglês (ref.)* | próprio | 2,38 | 0,64 | domingo | próprio | 2,59 |

**Leitura.** Os dias ficaram **abertos em quase todas as línguas**, com nome próprio ou de contagem. O tipo de nome não separa os grupos: o espanhol e o francês (nome próprio) têm G parecido com o grego e o árabe (contagem). **A hipótese que levantei a partir do português não se sustenta na forma forte.**

**O achado exploratório, que não estava previsto e não tem valor de decisão:** a abertura não cai em qualquer lugar. Ela fica, de forma consistente nas três camadas, **na fronteira da semana**:
- entre **domingo e segunda** em espanhol, francês, alemão, chinês, português e inglês;
- entre **sexta e sábado** em japonês e árabe; em árabe, sexta é o dia de reunião e o fim de semana começa nela;
- entre **sábado e domingo** em grego.

Nos meses, ao contrário, o lugar do maior intervalo varia de camada para camada, o que parece mais ruído do que uma emenda aberta.

**Nova hipótese, que precisaria de outro pré-registro:** o modelo não representa a semana pelo nome dos dias, e sim pela **convenção de calendário**: a semana como uma lista com começo e fim, cortada onde a cultura a corta (a segunda-feira, o fim de semana). O que abre o ciclo seria o costume de listar e organizar a semana, e não a palavra.

**Limites:** G, com 10 frases, é mais ruidoso que a medida do pré-registro 4, e mesmo os meses (que fecharam lá) tiveram G acima de 2 em várias línguas. O modelo de 2B conhece mal os dias em hebraico e árabe.
