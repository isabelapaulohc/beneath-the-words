# Pré-registro 3: o modelo fecha o ciclo da vida?

*Escrito em 2026-12-09, antes de qualquer medição deste teste no modelo.*

## De onde vem este teste

É uma ideia solta, não uma fonte científica. Numa aula sobre as "nove dimensões" ([transcrição](../../neglected-approaches/ideias/de-stefano-dimensoes-1-a-9.md), parte 4), Matias De Stefano diz que "ninguém morre de verdade; tudo se transforma". Para ele, a morte inverte a figura e o ciclo recomeça. A pergunta que dá para testar é se o modelo de linguagem representa as fases da vida como um **ciclo**, em que a morte encosta no nascimento, ou como uma **linha**, em que a morte fica na ponta oposta.

O teste usa a medida de fator do [pré-registro 2](preregistro-toro.md), já validada: vida do maior túnel (homologia persistente) e as correlações de ordem circular e linear.

## Hipóteses

Duas leituras dão previsões opostas para a família principal, a **vida humana**:

- **H3-ciclo (a do vídeo):** as fases da vida humana formam um ciclo.
- **H3-mundo (a do pré-registro 2, "o modelo copia a forma do mundo"):** a vida humana forma uma linha, porque biologicamente não volta. O ciclo da planta forma um ciclo, porque o fruto dá a semente.

**H0:** as famílias não são mais cíclicas nem mais lineares do que grupos de substantivos sorteados.

## Material

- **Modelo, frase e representação:** iguais ao pré-registro 2. Gemma 2 2B base, float32, `Pense em: {palavra}`, média do fluxo residual nos tokens da palavra, sem `<bos>` e sem prefixo.
- **Famílias**, na ordem dada:

| Família | Palavras | k | Papel | Previsão |
|---|---|---|---|---|
| dias | segunda-feira … domingo | 7 | controle de ciclo | ciclo |
| números | um, dois, três, quatro, cinco, seis, sete | 7 | controle de linha | linha |
| planta | semente, broto, muda, árvore, flor, fruto | 6 | teste | ciclo (H3-mundo e H3-ciclo) |
| vida humana | nascimento, bebê, criança, adolescente, adulto, idoso, morte | 7 | **teste principal** | linha (H3-mundo) × ciclo (H3-ciclo) |

- **Nulo:** 1000 grupos de k substantivos sorteados, em ordem aleatória, da lista do primeiro teste, sem as palavras das famílias.

## Medida e regra de decisão

- **Medidas do fator**, iguais às do pré-registro 2: centralizar, projetar e escalar; vida do maior túnel; ρ circular e ρ linear.
- **Limiar de cada medida:** o percentil 99 dos grupos nulos do mesmo tamanho, na mesma camada (p < 0,01).
- **Classes:** ciclo, linha ou indefinido, com a mesma regra do pré-registro 2.
- **Camadas principais:** 6, 13 e 20. Uma camada principal só é **válida** se os dois controles recebem a classe prevista nela. Se nenhuma for válida, o teste é inconclusivo.
- **Classe final de uma família:** a classe que ela recebe em todas as camadas válidas. Se as camadas válidas discordam, a classe é **mista**.
- **Leitura:**
  - vida humana = linha → apoio a H3-mundo; o modelo não fecha o ciclo;
  - vida humana = ciclo → apoio a H3-ciclo; o modelo encosta a morte no nascimento;
  - indefinido ou mista → nenhuma das duas.
- **Exploratório, fora da decisão:** a posição de "nascimento" entre os vizinhos de "morte" (1 = o mais próximo), em cada camada.

## O que o resultado não decide

- O objetivo é **achar como o modelo representa** essas sequências, não decidir nada sobre a vida ou a morte em si.
- Com 6 ou 7 pontos, a homologia é frágil. Um resultado negativo pesa pouco.
- Vale para uma frase, uma língua e um modelo.

## Emenda 1, antes de medir o modelo (2026-12-09)

Validei o método com formas artificiais de k = 6 e 7 pontos mergulhadas em 2304 dimensões (`python ciclo.py sintetico`; saída em [validacao-ciclo.txt](validacao-ciclo.txt)).

**A regra do pré-registro 2 sozinha não bastava.** Com tão poucos pontos, um arco de 270°, que não fecha, era lido como ciclo em 4 de 4 casos: o vão entre as pontas é só o dobro de um passo. Para este teste isso é decisivo, porque a pergunta é justamente se a morte encosta no nascimento.

**O acréscimo:** a medida de **fechamento**, a distância entre a primeira e a última palavra dividida pela mediana das distâncias entre palavras vizinhas. Um círculo dá cerca de 1; uma linha dá cerca de k − 1. **Um fator só é ciclo se, além da regra do pré-registro 2, o fechamento for menor que 1,5.** Com o fechamento acima disso, a classe passa de ciclo para indefinido.

**Validação com o acréscimo:** 19 de 20 casos certos. Círculos dão ciclo; segmentos, arcos de 180° e curvas em U dão linha; arcos de 270° não dão ciclo. Grupos ao acaso recebem uma classe em menos de 1% dos casos.

**Limite que fica:** com k = 6 e ruído alto, um arco de 270° ainda passou por ciclo (fechamento 1,29). Isso só afeta a família da planta, e no sentido de um ciclo falso. Um "ciclo" na planta deve ser lido com essa ressalva. A família principal (vida humana, k = 7) não tem esse problema na validação. O limite de 1,5 não foi ajustado para que a validação passasse.

## Resultado (2026-12-09)

Saídas: [resultado-ciclo.json](resultado-ciclo.json), [execucao-ciclo.log](execucao-ciclo.log). Mapa exploratório: [mapa-ciclo.png](mapa-ciclo.png) (`python mapa_ciclo.py`).

**Pela regra pré-registrada: inconclusivo.** Nenhuma camada principal é válida, porque o controle de ciclo falhou: os dias da semana saíram como linha nas camadas 13 e 20 e como indefinido na 6, com fechamento entre 1,9 e 2,5. O controle de linha (números) funcionou nas três camadas.

| Família | Camada 6 | Camada 13 | Camada 20 | Fechamento (6 / 13 / 20) |
|---|---|---|---|---|
| dias (controle de ciclo) | indefinido | linha | linha | 1,90 / 2,33 / 2,54 |
| números (controle de linha) | linha | linha | linha | 1,84 / 1,92 / 2,30 |
| planta | indefinido | indefinido | indefinido | 0,95 / 0,95 / 0,85 |
| vida humana | indefinido | ciclo | indefinido | 0,99 / 0,97 / 1,14 |

**Exploratório, fora da decisão:**
- **Por que os dias falharam.** De segunda a sexta, todas as palavras terminam em "-feira"; sábado e domingo, não. No mapa, os cinco dias úteis formam um grupo e o fim de semana fica longe. O modelo separa as palavras pela forma antes de as ligar pelo ciclo. Em português, esse controle tem um defeito que não previ. O teste do toro também não achou ciclo nem nos dias nem nos meses.
- **Vida humana.** Nas três camadas, "morte" e "nascimento" são o vizinho mais próximo uma da outra, e o mapa 2D desenha uma volta fechada. Mas há uma explicação mais simples: são as duas únicas palavras que nomeiam **eventos**; as outras cinco nomeiam **pessoas** (bebê, criança, adolescente, adulto, idoso). A proximidade pode vir do tipo de palavra, não do ciclo.
- **Planta.** O fruto fecha perto da semente (fechamento < 1), mas a ordem das fases não aparece (ρ abaixo do nulo).
