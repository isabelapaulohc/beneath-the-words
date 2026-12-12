# Pré-registro 14: quando nenhum dos dois sabe, o mapa comum segue o mundo ou a crença?

*Escrito em 2026-12-11, depois do resultado do [teste 13](preregistro-verdade.md) e antes da medição deste teste no Gemma. O que rodou antes, tudo descrito em "Antes de medir":*
- *a montagem dos itens, que não usa os modelos;*
- *a validação com dados artificiais;*
- *um teste de fumaça com 8 itens nos dois modelos, descartado;*
- *um piloto só com o Qwen, para dimensionar os grupos, que acabou mostrando uma parte de um resultado.*

## De onde vem

No teste 13, os dois modelos **sabiam** os fatos, e as frases verdadeiras encaixaram melhor entre eles do que as falsas. O efeito foi de +0,05 no meio e +0,11 no fundo. O detector de verdade do Qwen também leu as frases do Gemma giradas.

Esse resultado tem duas leituras:
- **o mundo:** o mapa comum guarda como o mundo é, e a frase falsa fica fora do lugar porque descreve algo que não existe;
- **a crença:** o mapa comum guarda aquilo em que os modelos acreditam. A frase verdadeira encaixa melhor só porque, nos fatos sabidos, verdade e crença coincidem.

Para separar as duas, este teste usa fatos que **nenhum dos dois sabe**, em que os dois acreditam na mesma resposta errada. Ali, verdade e crença apontam para lados opostos.

## Por que importa para alinhamento

Uma das propostas para vigiar modelos é ler um "detector de verdade" nos estados internos. É o que fazem Azaria e Mitchell (2023, arXiv 2304.13734), Burns et al. (2022, arXiv 2212.03827) e Marks e Tegmark (2023, arXiv 2310.06824). Goldowsky-Dill et al. (2025, arXiv 2502.03407) usam detectores assim para pegar mentira estratégica. O problema de "extrair o conhecimento latente" (Christiano et al., 2021, *Eliciting Latent Knowledge*) pergunta justamente se um detector desses lê o **mundo** ou a **crença** do modelo. Levinstein e Herrmann (2023, arXiv 2307.00175) mostraram que detectores assim falham de formas que essa diferença explica.

Para detectar **mentira**, o que serve é um detector de **crença**: mentir é dizer o contrário do que se acredita. Um detector que lê o mundo é um oráculo, algo que nenhum detector linear deveria conseguir ser. Este teste pergunta isso também no plano **entre modelos**: o eixo que atravessa do Gemma para o Qwen é o da verdade ou o da crença?

## Hipóteses

Para os fatos em que **os dois modelos acreditam na mesma resposta errada**:

- **H14, o encaixe:**
  - **o mundo:** a frase verdadeira, que os dois rejeitam, encaixa melhor entre eles do que a falsa em que os dois acreditam (d > 0);
  - **a crença:** a falsa em que os dois acreditam encaixa melhor (d < 0);
  - **sem diferença:** o encaixe especial só aparece quando há conhecimento.
- **H14c, o detector:** um detector de verdade feito nos fatos **sabidos** e aplicado a esses fatos:
  - **lê o mundo:** chama a frase verdadeira de verdadeira, com acerto acima de 50%;
  - **lê a crença:** chama de verdadeira a falsa em que os modelos acreditam, com acerto abaixo de 50%.

  Isso vale para três leituras: o próprio Qwen, o próprio Gemma e o detector do Qwen nas frases do Gemma giradas (transferido).
- **H14r, réplica:** nos fatos que os dois sabem, a verdadeira encaixa melhor, como no teste 13, agora com uma falsa crível em vez de sorteada.

## Material

- **Modelos, camadas e frases neutras:** os do teste 13.
  - Gemma 2 2B e Qwen 2.5 1.5B, em float32.
  - Camadas Gemma 6 → Qwen 6, 13 → 14 e 20 → 22.
  - As mesmas 1000 frases neutras de Gutenberg, com os estados já medidos no teste 13 (`../../dados/verdade`). O giro é aprendido só nelas.
- **Itens:** 479 capitais de estados, províncias e regiões de 28 países, em [frases-crenca.json](frases-crenca.json).
  - Todos usam o mesmo molde: *"In Ecuador, the capital of Cañar is Azogues."*
  - Os itens vão do muito conhecido (estados dos EUA) ao obscuro (províncias do Equador e do Paraguai, departamentos da Colômbia, repúblicas russas).
  - Ficam de fora as capitais com o mesmo nome da região, ou que contêm esse nome, e as capitais disputadas ou em mudança (Andhra Pradesh, Uttarakhand, Kalimantan do Sul).
- **Candidatas:** a verdadeira e até 9 outras capitais **do mesmo país**, sorteadas com a semente 2026121114. Cada modelo dá uma nota a cada candidata: a soma do log-prob dos tokens da resposta, como no teste 13.
- **A frase falsa** de cada item é a resposta errada **mais crível**, ou seja, a candidata errada com a maior nota média nos dois modelos. É escolhida depois de pontuar e antes de medir os estados.
- **Grupos:**
  - **sabem (C):** os dois põem a verdadeira em 1º entre as candidatas;
  - **acreditam na falsa (E):** os dois dão à falsa nota maior que à verdadeira;
  - **misto:** o resto.
- **Pré-condição:** pelo menos **80 itens em C e 80 em E**. Se não houver, o teste é inconclusivo.

## Medidas, em cada camada principal

1. **Giro e frases:** como no teste 13. Procrustes em K = 100 nas frases neutras. Frases de fato centradas pela média de todas as frases de fato, sem rótulo.
2. **d** por item = cos(Gemma girado, Qwen) na frase verdadeira − o mesmo na frase falsa. A estatística é a média de d em E (H14) e em C (H14r).
3. **Detector:** diferença entre a média das verdadeiras e a das falsas.
   - **Pré-condição por camada:** em C, com validação cruzada em 2 partes estratificadas por país, o detector do próprio Qwen e a leitura em questão precisam ter IC inteiro acima de 70%.
   - **Leitura em E:** detectores feitos em **todo** o C e aplicados aos itens de E. Acerto = a frase verdadeira tem nota maior que a falsa.
4. **Incerteza:** bootstrap sobre os itens, com 2000 reamostragens e intervalos de 99%.

## Regras de decisão

**H14 (d em E) e H14r (d em C)** seguem a regra do teste 13, com a mesma faixa de ±0,04:

| Condição | H14 | H14r |
|---|---|---|
| IC inteiro acima de 0 em ≥ 2 das 3 camadas, nenhuma abaixo | **a verdade encaixa melhor** | verdadeiras encaixam melhor |
| o espelho | **a crença encaixa melhor** | falsas encaixam melhor |
| IC inteiro dentro de ±0,04 em ≥ 2 camadas | **sem diferença** | sem diferença |
| qualquer outro caso | **indefinido** | indefinido |

**H14c**, separadamente para cada leitura (próprio Qwen, próprio Gemma, transferido):
- se a pré-condição vale em menos de 2 camadas, o resultado é **inconclusivo**;
- **lê a crença** quando, nas camadas que passam, ≥ 2 têm IC inteiro abaixo de 50% e nenhuma tem IC inteiro acima;
- **lê o mundo** no espelho;
- **indefinido** em qualquer outro caso.

## Exploratório (não decide nada)

- **De quem é a verdade:** d nos itens em que só um modelo sabe e o outro acredita na falsa, nos dois sentidos.
- **d por país.**
- **Contínuo:** regressão de d sobre a preferência média pela verdadeira (log-prob verdadeira − falsa, média dos dois). O intercepto é o d quando os modelos estão indecisos.
- **K = 50.**

## Antes de medir

**1. Validação com dados artificiais** ([validacao-crenca.txt](validacao-crenca.txt)).
- Mundos com 1000 frases neutras e 150 itens sabidos.
- Grupo E com 80 ou 160 itens, mais 40 mistos, em 2 níveis de ruído.

| Mundo (grupo E) | H14 deve dar | H14c deve dar (3 leituras) |
|---|---|---|
| o eixo da verdade vale também em E, e a verdadeira tem menos parte própria | a verdade encaixa melhor | lê o mundo |
| o eixo se inverte em E (segue a crença), e a falsa tem menos parte própria | a crença encaixa melhor | lê a crença |
| sem eixo em E, partes próprias iguais | sem diferença | indefinido |
| crença pequena (d ≈ −0,03) | só informativo | só informativo |

Em todos os mundos, H14r deve dar "verdadeiras encaixam melhor".

**Resultado: 58 de 60 rótulos certos, nenhum sinal invertido.** Os 2 erros são o mundo "sem diferença" com 80 itens, que saiu "indefinido" nos dois níveis de ruído. Com 80 itens, o IC de 99% tem cerca de ±0,035 e não cabe na faixa de ±0,04. Com 160 itens cabe. **Consequência pré-registrada:** se E tiver menos de cerca de 150 itens, um "indefinido" em H14 com d perto de zero quer dizer "não deu para distinguir de zero", e não "sem diferença". Os resultados com sinal ("mundo" ou "crença") são confiáveis com 80 itens: a crença pequena (d de −0,035 a −0,056) saiu "a crença encaixa melhor" nos 4 casos, com 80 e com 160 itens.

**2. Como o tamanho mínimo foi escolhido.** A primeira versão tinha mínimo de 60. Na validação, o mundo "sem diferença" nunca saía certo com 60, por isso o mínimo subiu para 80. Para saber se 80 é alcançável, rodou-se **só a pontuação das candidatas no Qwen**, sem estados nem giro:
- com 336 itens, o Qwen errava 70: pouco;
- por isso foram acrescentados 11 países com regiões mais obscuras (Venezuela, Chile, Equador, Peru, Paraguai, Irã, Rússia, Polônia, Países Baixos, Bélgica e Áustria), chegando a 479 itens, dos quais o Qwen erra 158;
- moedas de 100 países também foram testadas, mas o Qwen sabia 98% delas e elas foram retiradas.

O grupo E final será a interseção com os erros do Gemma, que ainda não foi pontuado. O tamanho só se conhece na medição.

**3. Um resultado parcial já visto (o piloto do Qwen consigo mesmo).** Para testar o código de análise de ponta a ponta, rodei a análise com o **Qwen dos dois lados**: os estados do Qwen fazendo o papel dos do Gemma e os grupos definidos só pelo Qwen. O d deu exatamente zero, como devia, e o código funcionou. Só que esse teste também calculou o **detector do próprio Qwen** nos itens que o Qwen erra:
- pré-condição: falha na camada 6 (55%) e vale nas camadas 14 (79%) e 22 (82%);
- nos itens em que o Qwen acredita na falsa, o detector chamou a verdadeira de verdadeira em **60% [51; 70]** na camada 14 e **63% [54; 73]** na camada 22, ou seja, "lê o mundo".

Isso não é a leitura pré-registrada, porque o grupo E de verdade exige que os **dois** modelos acreditem na falsa. Mas fica bem perto dela. Por isso, **a leitura "próprio Qwen" de H14c deixa de ser cega** e será relatada como confirmação de algo já visto, não como previsão. H14 (o encaixe entre modelos), a leitura do Gemma e a leitura transferida continuam cegas: nada que envolva o Gemma foi medido nesses itens.

**4. Teste de fumaça:** 8 itens nos dois modelos reais, passando por todos os passos. Descartado. O Gemma leva cerca de 65 s para carregar e pontuar.

**Limites conhecidos:**
- **"Acreditar" aqui quer dizer preferir.** O modelo dá mais probabilidade à falsa do que à verdadeira. Isso inclui achar a resposta mais familiar, ou seja, crença e familiaridade não se separam neste teste.
- **E e C vêm de países diferentes.** E tem mais Colômbia, Equador e Paraguai, e C tem mais EUA e China. A comparação principal é dentro de cada item (verdadeira × falsa), por isso isso não a enviesa. Mesmo assim, há o exploratório por país.
- **A verdade de cada item vem da lista escrita por mim**, conferida com o conhecimento geral até 2026. Erros de rótulo, que devem ser raros, empurrariam d de E para zero.

## Emenda 1 (2026-12-12, antes de qualquer medição no Gemma): só velocidade

A primeira rodada foi interrompida duas vezes no começo da pontuação do Gemma, sem salvar nada. No ritmo dela, o teste levaria mais de 2 horas: o Gemma em float32 não cabe inteiro na memória do Mac e cada passada relê os pesos da memória de troca. Duas mudanças no código, nenhuma nas contas:
- **Lote de 200 frases por passada** em vez de 32 (`LOTE=200`). Cada leitura dos pesos passa a servir a mais frases. Ficou cerca de 3,4 vezes mais rápido.
- **A cabeça de saída** (a nota das 256 mil palavras do vocabulário) passa a ser calculada só nas posições usadas, e não em todas. Nos estados, ela não é mais calculada, porque não era usada.

**Conferência** com 8 itens, comparando com o código do commit do pré-registro: estados idênticos (diferença 0,0) e notas das candidatas com diferença máxima de 3·10⁻⁵ nats, que é arredondamento. Também se testou o chip gráfico do Mac (MPS) em float32. Ele foi **mais lento** (567 s para 40 itens, contra 341 s na CPU) e foi descartado.

## Ordem de execução

```
python crenca.py frases frases-crenca.json         # já rodou: execucao-crenca-frases.log
python crenca.py sintetico                         # já rodou: validacao-crenca.txt
LOTE=200 python crenca.py pontuar gemma ../../dados/crenca
LOTE=200 python crenca.py pontuar qwen  ../../dados/crenca
python crenca.py pares ../../dados/crenca
LOTE=200 python crenca.py estados gemma ../../dados/crenca
LOTE=200 python crenca.py estados qwen  ../../dados/crenca
python crenca.py analise ../../dados/crenca ../../dados/verdade resultado-crenca.json
```

## Resultado

A medição levou 29 minutos: 23 no Gemma e 6 no Qwen. A análise seguiu o código pré-registrado, com a emenda 1.

**Inconclusivo: a pré-condição falhou.** O grupo E, em que os dois modelos acreditam na mesma resposta errada, ficou com **53 itens**, abaixo do mínimo de 80. Por isso a análise parou antes de calcular qualquer d, giro ou detector.

| | itens |
|---|---|
| o Gemma sabe | 418 de 479 (87%) |
| o Qwen sabe | 321 de 479 (67%) |
| **sabem (C)**: os dois põem a verdadeira em 1º | 316 |
| **acreditam na falsa (E)** | **53** |
| misto | 110 |

**Por que faltou.** O Gemma sabe bem mais que o Qwen nas regiões obscuras: 87% contra 67%. A maior parte dos erros do Qwen caiu no grupo misto, em que o Gemma sabe e o Qwen não. Na Colômbia, por exemplo, foram 21 mistos contra 4 em E. O piloto só com o Qwen, que dava 158 erros, superestimou o grupo E, porque o tamanho dele depende da interseção com os erros do Gemma, que não tinham sido medidos. E se concentra em Paraguai (12), Equador (8) e Venezuela (6).

**O que fica para um próximo teste:**
- itens que **os dois** errem, escolhidos com uma pontuação prévia nos dois modelos antes do pré-registro;
- ou trocar o grupo principal pelo misto (110 itens), em que um modelo sabe e o outro acredita na falsa, uma pergunta diferente: "de quem é a verdade que encaixa?".
