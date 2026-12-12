# Pré-registro 2: a geometria do modelo copia a topologia do mundo? (toro × cilindro)

*Escrito em 2026-12-09, depois do teste dos sólidos ([preregistro.md](preregistro.md)) e antes de qualquer medição deste teste nas famílias abaixo.*

## De onde vem este teste

O primeiro teste perguntava se famílias de conceitos formam **sólidos de Platão**. Nenhuma família passou, e H1 foi rejeitada. Um detalhe exploratório, que não conta como achado: a única família que chegou perto foram as **direções**, cuja estrutura no mundo já é um octaedro (três eixos com dois sentidos). Na camada 20 o octaedro foi a melhor forma, com desajuste de 0,525 (limite: 0,5) e p = 0,001.

Isso sugere outra pergunta, ligada à *Platonic Representation Hypothesis* (Huh et al., 2024): **o modelo não prefere uma forma ideal; ele copia a forma que a coisa tem no mundo.** Ciclos do mundo viram buracos; ordens sem volta viram linhas.

Em vez de encaixar formas exatas, este teste olha a **topologia**: quantos buracos uma forma tem, sem se importar se ela está esticada, amassada ou girada.

## Hipótese

**H2.** Quando uma expressão combina duas grandezas do mundo, a representação no modelo é o produto das formas dessas grandezas. Por isso:
- **dia da semana × hora do dia** (ciclo × ciclo) forma um **toro**;
- **mês × ano** (ciclo × linha) forma um **cilindro**.

**H0.** Os fatores dessas grades não são mais cíclicos ou lineares do que os fatores de grades montadas com substantivos sorteados.

O contraste entre as duas famílias é o centro do teste. Se o método achasse ciclo em tudo, o resultado não diria nada sobre o mundo. Ele precisa achar **ciclo onde o mundo é cíclico e linha onde o mundo é linear**.

## Material

- **Modelo:** Gemma 2 2B (base), pesos públicos, float32, o mesmo do primeiro teste.
- **Frase:** `Pense em: {expressão}`.
- **Representação:** a média do fluxo residual (2304 dimensões) sobre os tokens da expressão, sem o `<bos>` e sem o prefixo `Pense em:`. A média (e não o último token, como no primeiro teste) é usada porque cada expressão tem duas partes e as duas precisam entrar.
- **Famílias**, fixadas antes de medir:

| Família | Expressões | Grade | Previsão |
|---|---|---|---|
| dia × hora | `segunda-feira às 00h` … `domingo às 23h` | 7 × 24 = 168 | dias: ciclo · horas: ciclo → **toro** |
| mês × ano | `janeiro de 2000` … `dezembro de 2013` | 12 × 14 = 168 | meses: ciclo · anos: linha → **cilindro** |

- **Nulo:** para cada família, 100 grades do mesmo tamanho com a forma `{X} com {Y}`, em que X e Y são substantivos sorteados sem repetição da lista do primeiro teste (cerca de 347 palavras). As grades nulas passam pelo mesmo cálculo.

## Medida

Para cada grade e camada:

1. **Separar os fatores.** O centroide de cada linha da grade (por exemplo, a média das 24 horas de "terça-feira") dá a forma do primeiro fator. O centroide de cada coluna dá a do segundo.
2. **Produto.** O R² do modelo aditivo (efeito da linha + efeito da coluna) mede o quanto a nuvem inteira é a soma dos dois fatores. Se é, a forma da nuvem é o produto das formas dos fatores: círculo × círculo é um toro, círculo × segmento é um cilindro. Isso é um resultado matemático, não uma suposição do teste.
3. **Buraco.** A homologia persistente (Vietoris-Rips, pacote `ripser`) dos centroides do fator, depois de centralizar, projetar nas 10 direções principais e escalar pela distância quadrática média. Mede-se a **vida do maior túnel** (H1).
4. **Ordem.** Correlação de Spearman entre as distâncias dos centroides e (a) a distância circular entre posições, em que domingo encosta em segunda, e (b) a distância linear, em que 2013 fica longe de 2000.

## Regra de decisão

- **Limiares:** para cada fator e camada, o maior valor de cada medida (vida do túnel, ρ circular, ρ linear) entre as 100 grades nulas. Superar esse máximo equivale a p < 0,01.
- **Um fator é ciclo** se: túnel > limiar, **e** ρ circular > ρ linear, **e** ρ circular > limiar.
- **Um fator é linha** se: túnel ≤ limiar, **e** ρ linear > ρ circular, **e** ρ linear > limiar.
- Fora disso, o fator é **indefinido**.
- **Camadas principais:** 6, 13 e 20, de 26, as mesmas do primeiro teste. As outras são exploratórias.
- **Uma família confirma a previsão** se, numa mesma camada principal, os dois fatores recebem a classe prevista **e** o R² aditivo é ≥ 0,5.
- **H2 recebe apoio** só se **as duas** famílias confirmarem: o toro e o cilindro.
- **Exploratório, fora da decisão:** a homologia da nuvem inteira de 168 pontos (túneis e cavidades). Ver a emenda 1 para entender por que ela não entra na regra.

## O que o resultado não decide

- Um resultado positivo mostra que, neste modelo e nesta frase, **a topologia da representação acompanha a topologia do mundo** nesses dois casos. Isso apoia o realismo estrutural (o modelo aprende a estrutura das relações), não a tese metafísica de que "a realidade é geométrica".
- Um resultado negativo não prova que o modelo não tenha ciclos. Podem estar num subespaço pequeno, que a média sobre os tokens e as 10 direções principais diluem. Engels et al. (2024) acharam os círculos de meses e dias em poucas dimensões específicas.
- Um resultado positivo teria de se repetir com outras frases, em inglês e em outro modelo. Repetir em outro modelo é o teste direto da hipótese platônica.

## Emenda 1, antes de medir o modelo (2026-12-09)

Antes de usar o modelo, testei o método em formas artificiais mergulhadas em 2304 dimensões, com ruído (`python toro.py sintetico`; saída em [validacao-toro.txt](validacao-toro.txt)).

**O plano inicial não funcionava.** A ideia era contar os buracos da nuvem inteira: um toro deveria dar 2 túneis e 1 cavidade. Com uma grade de só 7 dias, o método achou **8 túneis e 56 cavidades** num toro perfeito. Quando os dois círculos têm tamanhos diferentes, cada uma das 7 cópias do círculo das horas aparece como um buraco à parte. Nenhum limiar fixo separava os buracos reais dos falsos em todos os casos.

**A troca.** Passei a testar cada fator separadamente e a obter a forma da nuvem pelo produto, que é a regra acima. A troca foi feita só com formas artificiais, sem nenhum dado do modelo.

**Validação do método final:** 18 de 18 casos certos.

| Caso artificial | Resultado |
|---|---|
| Toro com raios iguais e com raios desiguais (0,35 : 1, nos dois sentidos), ruído 0,15 e 0,5 | ciclo × ciclo |
| Cilindro, alturas 1,5 e 4 | ciclo × linha |
| Meses × arco de 270° (curva que não fecha) | ciclo × indefinido: **não** é lido como ciclo |
| Meses × anos fingindo ser ciclo (toro falso) | ciclo × ciclo: o método não força linhas onde há ciclo |
| Dias ao acaso × horas em ciclo | indefinido × ciclo |
| Grade nula nova | indefinido × indefinido |

**Ajuste no código, sem efeito na medida:** o modelo é carregado sem a camada de saída (`AutoModel` em vez de `AutoModelForCausalLM`). As representações das camadas são as mesmas; só deixa de calcular as probabilidades das palavras seguintes, que não são usadas. Isso reduziu o tempo de cerca de 25 s para cerca de 3 s por lote.

## Resultado (2026-12-09, depois do commit 8eea93f)

**H2 não recebeu apoio.** Nem o toro nem o cilindro apareceram. Nas três camadas principais, os **quatro** fatores foram classificados como **linha**, inclusive os três que são cíclicos no mundo.

| Fator | Previsto | Camada 6 | Camada 13 | Camada 20 |
|---|---|---|---|---|
| dias | ciclo | linha (ρc 0,61 · ρl 0,69) | linha (0,59 · 0,68) | linha (0,47 · 0,75) |
| horas | ciclo | linha (0,68 · 0,85) | linha (0,76 · 0,88) | linha (0,67 · 0,87) |
| meses | ciclo | linha (0,60 · 0,81) | linha (0,56 · 0,76) | linha (0,49 · 0,76) |
| anos | linha | linha (0,55 · 0,83) | linha (0,53 · 0,82) | linha (0,50 · 0,78) |

O R² aditivo ficou entre 0,98 e 1,00: as expressões são, de fato, a soma dos dois fatores.

**Leitura.** O modelo guarda a **ordem** das coisas (segunda antes de terça, janeiro antes de fevereiro), mas, nesta representação, **não fecha a volta**: domingo fica longe de segunda e dezembro longe de janeiro. Nenhum fator mostrou túnel acima do nulo, em nenhuma camada.

**Exploratório, sem valor de decisão:** nas camadas 0 a 2, os meses têm ρ circular um pouco maior que o linear (0,27 contra 0,14), com valores baixos. A homologia da nuvem inteira não mostrou cavidades relevantes em nenhuma camada.

**Limites da leitura** (já previstos na seção "O que o resultado não decide"):
- Os círculos de dias e meses que Engels et al. (2024) acharam ficam em poucas dimensões específicas. A média sobre os tokens e as 10 direções principais podem diluí-los.
- As horas foram escritas com algarismos (`07h`), e algarismos parecidos (`10`–`19`) tendem a se agrupar pela forma escrita, o que favorece a linha.
- Só um modelo pequeno (2B), em português.
