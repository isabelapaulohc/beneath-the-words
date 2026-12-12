# Pré-registro 5: o modelo fecha o ciclo da vida? (versão 2 do pré-registro 3)

*Escrito em 2026-12-09, depois do resultado da [versão 1](preregistro-ciclo.md) e antes de qualquer medição desta versão no modelo. Foi feito em paralelo ao [pré-registro 4](preregistro-subespaco.md), sem usar o resultado dele.*

## De onde vem esta versão

A versão 1 deu inconclusiva. O objetivo continua o mesmo: **achar como o modelo representa** as fases da vida, não decidir nada sobre a vida ou a morte em si. Dois problemas da versão 1 motivam esta:

1. **A mistura de eventos e pessoas.** Na família "vida humana", "morte" e "nascimento" foram vizinhas uma da outra nas três camadas, e o mapa desenhou uma volta fechada. Mas eram as duas únicas palavras que nomeiam eventos; as outras cinco nomeiam pessoas. A proximidade pode vir do tipo de palavra, não do ciclo.
2. **O controle de ciclo com defeito.** De segunda a sexta, os dias terminam em "-feira"; sábado e domingo, não. O modelo separou os dois grupos pela forma da palavra, e os dias não saíram como ciclo.

## Pergunta

Quando todas as palavras da família são do mesmo tipo (só fases ou só pessoas), a última ainda encosta na primeira?

- **Se o ciclo vem do sentido:** a família das fases e a das pessoas fecham (ciclo).
- **Se vinha da mistura de tipos:** as duas ficam abertas (linha ou indefinido).

## Material

- **Modelo, frase, representação e medidas:** iguais à versão 1. Gemma 2 2B base, float32, `Pense em: {palavra}`, média do fluxo residual nos tokens da palavra; túnel, ρ circular, ρ linear e fechamento, com a emenda 1 da versão 1 (ciclo exige fechamento < 1,5).
- **Famílias**, na ordem dada:

| Família | Palavras | k | Papel | Previsão |
|---|---|---|---|---|
| meses | janeiro … dezembro | 12 | controle de ciclo | ciclo |
| weekdays | Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday | 7 | controle de ciclo | ciclo |
| números | um, dois, três, quatro, cinco, seis, sete | 7 | controle de linha | linha |
| fases | nascimento, infância, adolescência, juventude, maturidade, velhice, morte | 7 | **teste principal** | em aberto |
| pessoas | recém-nascido, bebê, criança, adolescente, adulto, idoso, falecido | 7 | teste | em aberto |

- **Os dois controles de ciclo.** Os meses não têm diferença de forma entre as palavras. Os dias em inglês também não: todos terminam em "-day". O teste do toro não achou ciclo nos meses, mas lá cada expressão era "mês de ano", e a média misturava as duas partes. Aqui cada mês aparece sozinho. Como nenhum ciclo apareceu até agora com este método, os dois controles juntos medem se o método consegue ver um ciclo neste modelo.
- **Nulo:** 1000 grupos de k substantivos sorteados (k = 7 e k = 12), da lista do primeiro teste, sem as palavras das famílias.

## Regra de decisão

- **Limiares:** percentil 99 do nulo do mesmo tamanho, na mesma camada.
- **Camadas principais:** 6, 13 e 20. Uma camada é **válida** se os números dão linha **e** pelo menos um dos dois controles de ciclo dá ciclo.
- **Classe final de cada família de teste:** a classe que ela recebe em todas as camadas válidas. Se as camadas válidas discordam, a classe é **mista**. Se nenhuma camada é válida, o teste é **inconclusivo**, e isso diz que o método não vê ciclos neste modelo.
- **Leitura:**
  - fases = ciclo → a volta fechada da versão 1 não dependia da mistura de eventos e pessoas;
  - fases = linha ou indefinido → a volta da versão 1 provavelmente vinha da mistura;
  - a família das pessoas é lida do mesmo jeito, como confirmação independente.

## Exploratório, fora da decisão

- O vizinho mais próximo de cada palavra e o posto da primeira palavra entre os vizinhos da última ("nascimento" para "morte"; "recém-nascido" para "falecido").
- O mapa 2D de cada família nas camadas principais (`python mapa_ciclo.py --v2 mapa-ciclo-2.png`).

## Limites conhecidos antes de medir

- **A forma das palavras ainda pesa um pouco.** "infância" e "adolescência" têm terminações parecidas. "recém-nascido" contém "nascido", e "falecido" termina igual. Uma proximidade só entre esses pares deve ser lida com cuidado.
- **Duas famílias de 7 pontos.** A homologia continua frágil, e um resultado negativo pesa pouco.
- **Uma frase, um modelo, e os dias em inglês dentro de uma frase em português.**

## Validação do método

O método é o da versão 1, já validado para k = 7 ([validacao-ciclo.txt](validacao-ciclo.txt)). Para k = 12 (os meses), a validação sintética será rodada antes de medir o modelo, com `python ciclo2.py sintetico`.

## Emenda 1, antes de medir o modelo (2026-12-09)

Rodei a validação sintética (`python ciclo2.py sintetico`; saída em [validacao-ciclo-2.txt](validacao-ciclo-2.txt)): 19 de 20 casos certos. Com 12 pontos, todos os casos deram certo. O erro foi com 7 pontos: um arco de 270° com ruído alto teve fechamento 1,40 e passou por ciclo. Na versão 1, o mesmo caso deu 1,40 e ficou indefinido só porque outro critério falhou. Ou seja, **com 7 pontos e muito ruído, um arco quase fechado fica perto do limite de 1,5**.

O limite não muda. Acrescento uma **regra de leitura**, fixada antes de medir: uma família de teste classificada como ciclo com fechamento entre 1,3 e 1,5 em alguma camada válida é relatada como **"ciclo fraco"**, ou seja, indistinguível de um arco quase fechado.

## Resultado (2026-12-09)

Saídas: [resultado-ciclo-2.json](resultado-ciclo-2.json), [execucao-ciclo-2.log](execucao-ciclo-2.log). Mapa exploratório: [mapa-ciclo-2.png](mapa-ciclo-2.png).

**Pela regra pré-registrada: inconclusivo.** Nenhuma camada é válida, porque nem os meses nem os dias em inglês saíram como ciclo. O controle de linha (números) funcionou de novo nas três camadas.

| Família | Classe (6 / 13 / 20) | Fechamento (6 / 13 / 20) | ρ circular > limiar? | Maior túnel > limiar? |
|---|---|---|---|---|
| meses (ciclo conhecido) | indef. / linha / linha | 1,15 / 1,26 / 1,22 | sim, nas 3 | não, nas 3 |
| weekdays (ciclo conhecido) | indef. / linha / linha | 1,16 / 1,31 / 1,41 | sim, nas 3 | só na 6 |
| números (linha conhecida) | linha / linha / linha | 1,84 / 1,92 / 2,30 | sim, nas 3 | não, nas 3 |
| fases | linha / linha / linha | 1,16 / 1,16 / 1,18 | sim, nas 3 | não, nas 3 |
| pessoas | indef. / indef. / indef. | 0,98 / 1,00 / 0,98 | sim, nas 3, e acima de ρ linear | não, nas 3 |

**Exploratório, fora da decisão:**
- **O critério do túnel não vê ciclos neste modelo.** No mapa 2D, os meses e os dias em inglês desenham voltas fechadas e na ordem. Mesmo assim, o maior túnel (homologia nas 10 direções principais) não passou do nulo em nenhum dos dois. O pré-registro falhou por causa da régua, não por falta de ciclos.
- **Pelo fechamento, as famílias da vida ficam do lado dos ciclos.** Os ciclos conhecidos fecham entre 1,15 e 1,41; a linha conhecida, entre 1,84 e 2,30. As fases fecham entre 1,16 e 1,18, com "morte" como vizinha mais próxima de "nascimento" nas três camadas. As pessoas fecham em cerca de 1,0, e a ordem delas é mais circular que linear nas três camadas.
- **Cuidados.** (1) Pontos sem estrutura também dão fechamento perto de 1, porque em muitas dimensões ficam todos à mesma distância. O fechamento só tem sentido junto com uma ordem acima do nulo, como acontece aqui. (2) "recém-nascido" e "falecido" terminam igual. (3) Na projeção principal, qualquer sequência ordenada tende a virar um arco em "U", o efeito ferradura. Por isso os números também parecem curvos, mas não fecham.
