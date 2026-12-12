# Pré-registro 12: a régua do giro tem piso? O encaixe cresce com o tamanho do modelo?

*Escrito em 2026-12-11, depois do resultado do [teste 11](preregistro-capital.md) e antes de qualquer medição deste teste nos modelos. Antes de escrever, rodaram só a validação com dados artificiais, um teste de fumaça (Pythia 70m com 20 palavras, descartado) e a análise inteira com números sorteados no lugar dos mapas, para achar erros de código.*

## De onde vem

O [teste 8](preregistro-ponte.md) achou que o mapa de palavras do Gemma e o do Qwen têm praticamente o mesmo formato. Só girar alcança cerca de 94% do encaixe que se teria deformando o mapa à vontade, e isso vale em quase todas as camadas. Faltam duas perguntas para esse resultado ganhar peso.

1. **A régua tem piso?** Se dois modelos **sem nenhum treino** também parecessem "encaixar por giro", o 94% seria uma propriedade da matemática ou da arquitetura, e não do que os modelos aprenderam. Ainda não sabemos quanto a régua marca quando não há nada para medir.
2. **O encaixe cresce com o tamanho?** A hipótese da representação platônica (Huh et al., 2024) prevê que modelos maiores e melhores ficam mais parecidos entre si. Se isso vale, um modelo pequeno deveria encaixar pior no Gemma e no Qwen do que um modelo grande treinado com os mesmos textos.

A família **Pythia** (EleutherAI) responde às duas. São seis tamanhos treinados com os mesmos textos (o Pile), na mesma ordem e com o mesmo vocabulário. A EleutherAI também publicou o estado de cada modelo **antes do treino** (`step0`) e em pontos intermediários do treino. Isso dá ao mesmo tempo um piso honesto, que é o mesmo modelo antes de aprender, e uma escada de tamanhos. De quebra, o Pythia é uma **terceira família**, com outra empresa e outros textos.

## Hipóteses

- **H12a (a régua tem piso):** o Pythia 1B sem treino não "encaixa por giro" no Gemma nem no Qwen, e o 1B treinado encaixa muito mais.
- **H12a' (a régua é trivial):** o Pythia 1B sem treino já sai como "mesmo formato".
- **H12b (cresce com o tamanho):** o encaixe do giro com o Gemma e com o Qwen sobe com o número de parâmetros.
- **H12b' (diminui com o tamanho):** o encaixe cai com o tamanho.
- **H12c (terceira família):** o maior Pythia, o 2.8B, tem o mesmo formato que o Gemma e que o Qwen.

## Material

- **Referências**, do teste 8 e sem medir de novo: os mapas do **Gemma 2 2B** e do **Qwen 2.5 1.5B**, nas camadas principais Gemma 6/13/20 e Qwen 6/14/22.
- **Palavras, divisão e representação:** as mesmas do teste 8:
  - as 1000 palavras de [palavras-ponte.json](palavras-ponte.json), com as mesmas 500 de ajuste e 500 de teste;
  - representação de cada palavra = média do fluxo residual nos tokens dela, depois média sobre as 5 frases de `FRASES`.
  
  No Pythia, uma palavra pode ocupar mais de um token, e aí entra a média desses tokens, como no Gemma.
- **Escada de tamanhos**, todos na versão final (`main`, que é o passo 143000), em float32:

  | Modelo | Parâmetros | Camadas | Largura | Camadas usadas (¼, ½, ¾) |
  |---|---|---|---|---|
  | Pythia 70M | 70 milhões | 6 | 512 | 1, 3, 5 |
  | Pythia 160M | 162 milhões | 12 | 768 | 3, 6, 9 |
  | Pythia 410M | 405 milhões | 24 | 1024 | 6, 12, 18 |
  | Pythia 1B | 1,01 bilhão | 16 | 2048 | 4, 8, 12 |
  | Pythia 1.4B | 1,41 bilhão | 24 | 2048 | 6, 12, 18 |
  | Pythia 2.8B | 2,78 bilhões | 32 | 2560 | 7, 16, 25 |

  A camada usada é a de mesma profundidade relativa das camadas principais do teste 8: `round(f × n_camadas)`, com f = 6/26, 13/26 e 20/26.
- **Piso:** Pythia 1B no passo 0 (`step0`), ou seja, os pesos sorteados antes de qualquer treino, com as mesmas camadas do 1B treinado.
- **Trajetória** (só exploratório): Pythia 1B nos passos 1000, 8000 e 32000.
- **Download:** cerca de 28 GB no total.
- **Combinações:** cada Pythia é comparado com 2 referências (Gemma e Qwen) em 3 profundidades. São **6 combinações**. O Pythia é sempre a origem e a referência é o destino, assim o alvo é o mesmo para todos os tamanhos.

## Medidas

O encaixe é o mesmo do teste 8:
- preparação (centrar pela média do ajuste e aplicar uma escala global);
- as K = 100 direções principais de cada mapa;
- três encaixes aprendidos só nas 500 palavras de ajuste: giro com escala global, deformação livre (ridge com validação cruzada) e giro com pares embaralhados.

Nas 500 palavras de teste:

- **rótulo**, com a mesma regra do teste 8: *mesmo formato*, *formatos diferentes*, *sem relação* ou *indefinido*. Ela usa o acerto do vizinho mais próximo e g = R²(giro) / R²(deformação livre);
- **correlação do giro**, que é a **medida nova** deste teste:
  
  `correlação = Σ⟨giro(x), y⟩ / √(Σ|giro(x)|² · Σ|y|²)`
  
  As somas correm sobre as palavras de teste. Em palavras: o quanto o mapa do Pythia, depois de girado, aponta para o mesmo lugar que o mapa da referência, palavra por palavra. Vale cerca de 0 quando não há nada em comum, **seja qual for a largura do modelo**, e 1 quando o encaixe é perfeito. Por que ela e não o R², ver a validação abaixo;
- **incerteza:** bootstrap com 2000 reamostragens das palavras de teste e intervalos de 99%. As **mesmas** reamostragens são usadas para todos os modelos, então as comparações entre modelos são pareadas, palavra a palavra.

## Regras de decisão

**H12a, o piso.** Para cada uma das 6 combinações:
1. o rótulo do 1B **sem treino** não pode ser "mesmo formato";
2. a correlação do 1B treinado − a do 1B sem treino precisa ter IC inteiro **acima de 0,2**.

| Resultado | Leitura |
|---|---|
| as duas condições valem nas 6 combinações | **a régua tem piso** (H12a com apoio) |
| o 1B sem treino sai "mesmo formato" em 3 ou mais combinações | **a régua é trivial** (H12a' com apoio) |
| qualquer outro caso | **indefinido** |

**H12b, a escada.** Em cada combinação, ajusta-se a inclinação da correlação do giro contra log₁₀(parâmetros) nos 6 tamanhos. É uma reta de mínimos quadrados, e o IC vem do bootstrap conjunto.

| Resultado | Leitura |
|---|---|
| inclinação com IC inteiro acima de 0 em pelo menos 4 das 6 combinações, e nenhuma com IC inteiro abaixo de 0 | **cresce** (H12b com apoio) |
| o espelho: pelo menos 4 abaixo de 0 e nenhuma acima | **diminui** (H12b' com apoio) |
| qualquer outro caso | **indefinido** |

**H12c, a terceira família.** O Pythia 2.8B precisa sair "mesmo formato" em pelo menos 2 das 3 profundidades contra o Gemma **e** em pelo menos 2 das 3 contra o Qwen, sem nenhuma "formatos diferentes". É a mesma regra de apoio do teste 8, aplicada a cada referência.

**Se H12a não tiver apoio**, H12b e H12c serão relatadas, mas não poderão ser lidas como evidência de geometria aprendida. Nesse caso o teste 8 também precisará ser relido.

## O que cada resultado diria

- **Piso e escada crescendo:** o formato comum vem do treino, e fica mais comum quanto maior o modelo. É o que a hipótese platônica prevê.
- **Piso, mas escada indefinida ou plana:** o formato comum vem do treino, mas já está completo nos modelos pequenos. Seria uma convergência que não depende do tamanho, pelo menos entre 70 milhões e 3 bilhões de parâmetros.
- **Régua trivial:** o "mesmo formato" do teste 8 seria em boa parte efeito da arquitetura ou do método, e não do aprendizado.

## Exploratório (não decide nada)

- **Trajetória do treino:** o Pythia 1B nos passos 0, 1000, 8000, 32000 e 143000, contra o Gemma e o Qwen. A pergunta é em que momento do treino a geometria comum aparece.
- **Todas as camadas** do Pythia 2.8B contra o Qwen, como o gráfico do teste 8.
- **Todas as camadas** do Pythia 1.4B contra o Pythia 2.8B. Os dois têm **o mesmo vocabulário**, então isso testa a ideia de que a queda na última camada do teste 8 vem dos vocabulários diferentes. Se a queda sumir entre modelos de mesmo vocabulário, a ideia ganha força.
- **RSA** (semelhança das distâncias, sem nenhum encaixe) de cada tamanho contra o Qwen, na camada do meio.

## Antes de medir: validação e calibração

**Dados artificiais.** Escadas de 6 "modelos" com as larguras da Pythia (512 a 2560). Cada um compartilha com a referência uma fração `a` de um mesmo mundo latente (300 dimensões, espectro em lei de potência) e tem o resto próprio. São 6 combinações independentes por escada, em 3 níveis de ruído:

| Escada artificial | Fração compartilhada | Deve sair como |
|---|---|---|
| cresce | 0,3 → 0,8 | cresce |
| plana | 0,55 em todos | indefinido |
| diminui | 0,8 → 0,3 | diminui |
| nula | 0 em todos | indefinido |
| cresce pouco | 0,5 → 0,6 | só informativo |
| piso | 0 contra 0,8 | régua com piso |

**Critério:** todas certas. **Resultado: 15/15** ([validacao-escada.txt](validacao-escada.txt)). A escada plana e a nula nunca passaram de 1 combinação com sinal em 6. A escada que cresce pouco foi detectada nos 3 níveis de ruído.

**Como o método chegou aqui.**

1. **O primeiro script de validação marcou 3 erros que não eram da regra.** Na escada plana, o esperado estava escrito "plano", um rótulo que a regra não tem. A regra respondeu "indefinido", que é o certo. O esperado foi corrigido. Nessa mesma correção entraram a escada nula e a escada que cresce pouco.
2. **A medida da escada era o R² do giro, e foi trocada pela correlação.** Ao rodar a análise inteira com números sorteados no lugar dos mapas reais, o R² do giro, que deveria ficar perto de 0 em todos os tamanhos, foi de −0,43 no 70M a −0,12 no 1B. Isso fabricaria uma escada "que cresce" a partir de puro ruído.
   - **A causa:** o R² penaliza o tamanho do mapa girado, e esse tamanho, quando é ruído, depende da largura do modelo.
   - **A correção:** a correlação só olha para o quanto os dois mapas apontam para o mesmo lado, e fica em cerca de 0 com ruído em qualquer largura. Com dados sorteados, as 6 inclinações ficaram entre −0,007 e +0,004, todas com IC contendo 0.
   - **A confirmação:** na validação final, a regra aplicada ao R² teria dito "cresce" na escada nula com ruído 1,0. Aplicada à correlação, disse "indefinido" nos 3 níveis.
   
   O rótulo de cada combinação continua com a regra do teste 8 (acerto e g), que já tinha uma proteção para esse caso: g vale 0 quando R²(deformação livre) < 0,05.

## Ordem de execução

```
python escada.py sintetico                                   # já rodou: validacao-escada.txt
python escada.py medir pythia-70m ../../dados/ponte          # e os outros 9 modelos (ESCADA, PISO, TRAJETORIA)
python escada.py analise ../../dados/ponte resultado-escada.json
```

## Resultado

*Medido e analisado em 2026-12-11 ([medição](execucao-escada-medir.log), [análise](execucao-escada.log), [números](resultado-escada.json)). O Pythia 2.8B levou 50 minutos para medir, contra 1 a 2 minutos dos outros, provavelmente por falta de memória. Isso não muda o resultado.*

**H12a com apoio: a régua tem piso.** O Pythia 1B sem treino sai "sem relação" nas 6 combinações:
- o acerto do giro fica entre 0% e 0,4%;
- a correlação fica entre −0,015 e −0,009;
- o mesmo modelo treinado fica de 0,75 a 0,85 acima, com IC inteiro acima de 0,73.

O encaixe do teste 8 não vem da arquitetura nem do método. Ele vem do que o modelo aprendeu.

**H12b com apoio: o encaixe cresce com o tamanho.** A inclinação da correlação do giro é positiva, com IC inteiro acima de 0, nas **6 de 6** combinações: de +0,05 a +0,11 por década de parâmetros.

| Correlação do giro com… | 70M | 160M | 410M | 1B | 1.4B | 2.8B |
|---|---|---|---|---|---|---|
| Gemma (camada 13) | 0,66 | 0,71 | 0,80 | 0,82 | 0,82 | 0,82 |
| Qwen (camada 14) | 0,61 | 0,66 | 0,75 | 0,74 | 0,76 | 0,76 |
| RSA com o Qwen, sem encaixe (exploratório) | 0,58 | 0,70 | 0,77 | 0,76 | 0,77 | 0,78 |

**Leitura honesta da escada:** quase toda a subida acontece entre 70M e 410M. De 1B a 2.8B a curva fica praticamente plana. A regra pré-registrada pede só inclinação positiva, e por isso diz "cresce". Mas o que os números mostram é mais parecido com **crescer e depois saturar**. Os modelos pequenos também mudam de rótulo:
- o 70M e o 160M saem "mesmo formato" só na camada de ¼. Nas outras ficam "indefinido", com g entre 0,67 e 0,80;
- do 410M em diante, todas as combinações saem "mesmo formato".

Ou seja, modelos pequenos têm parte da geometria, mas deformada. Os maiores têm o mesmo formato.

**H12c com apoio: a terceira família tem o mesmo formato.** O Pythia 2.8B sai "mesmo formato" nas 3 profundidades, contra o Gemma (g de 0,88 a 0,91) e contra o Qwen (g de 0,92 a 0,95). O Pythia é de outra organização (EleutherAI) e foi treinado com outros textos (o Pile).

### Exploratório

**A geometria aparece cedo no treino.** Correlação do Pythia 1B com o Gemma, camada 13:

| passo do treino | 0 | 1000 | 8000 | 32000 | 143000 (final) |
|---|---|---|---|---|---|
| fração do treino | 0% | 0,7% | 5,6% | 22% | 100% |
| correlação | −0,01 | 0,65 | 0,78 | 0,80 | 0,82 |

Com menos de 1% do treino, o modelo já tem a maior parte do encaixe. Com cerca de 6%, já está quase no final. O formato (g) segue o mesmo caminho: 0,75 no passo 1000 e cerca de 0,9 do passo 8000 em diante.

**A queda da última camada não se repetiu.** No teste 8, a última camada do Gemma contra a do Qwen caiu para g = 0,81. Aqui não aparece queda:
- Pythia 1.4B contra Pythia 2.8B, mesmo vocabulário: a última camada é a de maior correlação (0,92);
- Pythia 2.8B contra Qwen, vocabulários diferentes: a última camada também é a de maior correlação (0,87, g = 0,93).

A ideia de que a queda vinha dos vocabulários diferentes **não** ganha força. Parece ser algo da última camada do Gemma.

**Todas as camadas.** O Pythia 2.8B contra o Qwen fica com correlação entre 0,72 e 0,81 e g entre 0,87 e 0,96 da camada 1 em diante. Entre dois Pythias, que têm os mesmos textos e o mesmo vocabulário, o encaixe é ainda maior: correlação de 0,81 a 0,92 e g de 0,94 a 0,97.

### Conclusão

1. A geometria comum do teste 8 **não é um artefato**: um modelo sem treino não tem nada dela.
2. Ela **aparece com o aprendizado**, e cedo.
3. Ela fica **mais completa nos modelos maiores**, até uns 400 milhões de parâmetros, e depois se estabiliza.
4. Ela vale para **três famílias** treinadas por organizações diferentes com textos diferentes.

O limite continua o mesmo do teste 8: palavras soltas em inglês, e modelos de até 3 bilhões de parâmetros.

### Depois do resultado: todas as camadas, todos os pares (exploratório, não pré-registrado)

Esta análise foi feita depois de ver o resultado acima ([script](camadas_escada.py), [log](execucao-escada-camadas.log), [números](resultado-escada-camadas.json)). Ela compara os 8 modelos treinados, dois a dois, o que dá 28 pares, em todas as camadas e sem bootstrap. A origem é sempre o modelo com menos camadas.

**A queda da última camada é do Gemma.** A última camada do Gemma encaixa pior que as do meio contra **todos** os parceiros, e não só contra o Qwen. Isso vale com o Gemma como origem ou como destino:

| Par | g nas camadas do meio (mediana) | g na última | reconhece na última |
|---|---|---|---|
| Gemma → Qwen | 0,94 | 0,81 | 91% |
| Gemma → Pythia 2.8B | 0,92 | 0,82 | 94% |
| Pythia 1B → Gemma | 0,90 | 0,86 | 93% |
| Pythia 410M → Gemma | 0,88 | 0,83 | 93% |

Nas outras camadas, o reconhecimento fica entre 98% e 99%. Já a última camada do Qwen e a dos Pythias a partir do 160M **não caem**: contra todos os parceiros, ficam iguais ou acima das camadas do meio. Por exemplo, Pythia 1.4B → Qwen tem g = 0,93 na última camada, e Pythia 1B → Pythia 2.8B tem g = 0,96. Ou seja, os modelos não divergem em geral nas camadas finais: quem diverge é o Gemma. O Pythia 70M também cai no fim (g de 0,60 a 0,78), mas ele é o modelo cujo formato já era o mais deformado.

**Uma limitação que esta análise mostrou:** g depende um pouco da direção. Qwen → Pythia 2.8B tem g mediana de 0,81, enquanto Pythia 2.8B → Qwen, no exploratório principal, fica entre 0,87 e 0,96. A deformação livre prevê melhor em um sentido que no outro. O reconhecimento e a correlação mudam pouco com a direção. As regras pré-registradas usaram sempre a mesma direção (Pythia → referência), então não são afetadas.
