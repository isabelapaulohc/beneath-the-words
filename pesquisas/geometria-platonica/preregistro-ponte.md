# Pré-registro 8: um giro basta? Dois modelos de famílias diferentes têm mapas com o mesmo formato?

*Escrito em 2026-12-10, depois do resultado do [teste 7](preregistro-distancia.md) e antes de qualquer medição deste teste nos modelos. Antes de escrever, rodaram só a escolha das palavras, que usa o corpus e o tokenizador do Qwen sem passar texto pelo modelo, e a validação com dados artificiais.*

## De onde vem

Os testes 1 a 7 olharam para dentro de **um** modelo, o Gemma 2 2B. Este teste pergunta se o mapa de palavras dele tem **o mesmo formato** que o mapa de outro modelo, de outra empresa, treinado com outros dados. O nome dessa geometria fica em aberto. Pode ser a "platônica" da hipótese de Huh et al. (2024), ou outra que ainda não conhecemos. O teste pergunta só se ela é compartilhada.

A imagem é a de dois mapas da mesma cidade, feitos por pessoas que nunca se falaram. Se os dois desenharam a mesma cidade, basta **girar** um para encaixar no outro. Se cada um desenhou a sua, só **deformando** o papel (esticando e entortando) dá para forçar o encaixe.

**O que já se sabe e não conta como evidência:**
- **Wenzel (2026, [arXiv 2607.14103](https://arxiv.org/html/2607.14103)):** levou conceitos do Llama 3.1 8B para o Mistral 7B com um giro, acertando até 92% num teste de recuperação. Mas os dois modelos têm a mesma largura (4096) e arquitetura parecida, não houve controle de âncoras embaralhadas, e a recuperação foi por cosseno: o Mistral não "leu" nada.
- **Universal Neuralese (2026, [arXiv 2612.08683](https://arxiv.org/html/2612.08683)):** usou giros entre famílias, mas sempre com um tradutor treinado entre emissor e receptor. O receptor foi o Qwen 2.5 1.5B Instruct.
- **Marincat (2026, [arXiv 2609.11365](https://arxiv.org/html/2609.11365)):** num ambiente artificial, o giro foi o melhor encaixe e mesmo assim não bastou. O autor fala em "dialetos privados".
- **StateBridge (2026, [arXiv 2608.13317](https://arxiv.org/html/2608.13317)):** usou um giro sem treino, mas sempre dentro do mesmo modelo.

**O que é novo aqui:**
1. dois modelos pequenos de famílias diferentes e com **larguras diferentes** (2304 e 1536);
2. a comparação direta **giro × deformação livre** como medida de formato;
3. controles de âncoras embaralhadas e de giro aleatório;
4. o receptor **usando** o pensamento girado, sem nenhuma peça treinada.

## Hipóteses

- **H8 (mesmo formato):** o giro explica quase tanto da posição das palavras quanto a deformação livre.
- **H8' (formatos diferentes):** a deformação livre encaixa bem, mas o giro não.
- **H8b (o Qwen lê):** o pensamento do Gemma, girado para o espaço de entrada do Qwen, faz o Qwen escolher a palavra certa entre 4 mais vezes que o acaso e que os controles.
- **H0:** resultado indefinido.

## Material

- **Modelos:**
  - **Gemma 2 2B base** (Google): 26 camadas, largura 2304, float32;
  - **Qwen 2.5 1.5B base** (Alibaba): 28 camadas, largura 1536, float32.
  
  Cada um é carregado sozinho.
- **Palavras:** 1000 palavras em inglês, de [palavras-ponte.json](palavras-ponte.json), escolhidas por uma regra fixa no corpus Gutenberg do teste 7 ([log](execucao-ponte-palavras.log)):
  - pelo menos 100 ocorrências e presença em pelo menos 21 dos 42 livros;
  - pelo menos 3 letras;
  - ficam de fora as 100 mais frequentes, que são quase todas gramaticais;
  - em seguida, as primeiras que viram **um token só** no Qwen (" palavra", com espaço), para que o Qwen possa ler cada uma numa posição só;
  - ficam de fora *apple* e *violin*, que aparecem nos exemplos do prompt da parte B.
  
  **Viés conhecido:** é vocabulário de livros antigos (soul, mind, reason, beast…).
- **Divisão:** sorteio fixo (semente 2026121008). São 500 palavras de **ajuste**, das quais o giro aprende, e 500 de **teste**, que o giro nunca vê. Todas as medidas abaixo são feitas nas palavras de teste.
- **Representação de cada palavra:** a média do fluxo residual nos tokens da palavra, e depois a média sobre as 5 primeiras frases em inglês de `FRASES` ([subespaco.py](subespaco.py)).
- **Camadas principais, na mesma profundidade relativa:** Gemma 6 → Qwen 6, Gemma 13 → Qwen 14, Gemma 20 → Qwen 22.

## Parte A: os mapas têm o mesmo formato?

1. **Preparação, em cada modelo e camada:** subtrair a média das palavras de ajuste e dividir por uma escala global. A escala não deforma o mapa.
2. **Dimensões:** ficar com as **K = 100** direções principais de cada mapa, calculadas nas palavras de ajuste. É isso que permite comparar larguras diferentes.
3. **Três encaixes**, aprendidos só nas palavras de ajuste:
   - **giro:** rotação mais uma escala global (Procrustes ortogonal). Mantém o formato;
   - **deformação livre:** um mapa linear qualquer (ridge), com λ escolhido por validação cruzada em 5 partes dentro do ajuste;
   - **embaralhado:** giro aprendido com os pares de palavras trocados. É o controle de acaso.
4. **Medidas nas palavras de teste:**
   - **R²:** quanto da posição das palavras cada encaixe explica;
   - **g = R²(giro) / R²(deformação livre)**, que é a medida de formato. g vale 0 quando R²(deformação livre) < 0,05;
   - **acerto:** depois do encaixe, a palavra mais próxima (por cosseno) entre as 500 de teste é a própria palavra? O acaso é 0,2%.
5. **Incerteza:** bootstrap sobre as 500 palavras de teste, com 2000 reamostragens e intervalos de 99%.

**Rótulo por camada** (IC = intervalo de 99%):

| Condição | Rótulo |
|---|---|
| acerto do giro com IC inteiro acima de 5% e g com IC inteiro ≥ 0,8 | **mesmo formato** |
| acerto da deformação livre com IC inteiro acima de 5% e g com IC inteiro < 0,7 | **formatos diferentes** |
| acerto da deformação livre com IC inteiro abaixo de 5% | **sem relação** |
| qualquer outro caso | **indefinido** |

- **H8 recebe apoio:** "mesmo formato" em pelo menos 2 das 3 camadas principais e nenhuma camada com "formatos diferentes".
- **H8' recebe apoio:** a mesma regra, trocando os papéis.

## Parte B: o Qwen lê o pensamento girado?

1. **Mensagem:** o pensamento do Gemma sobre cada palavra, na camada principal, é girado como na parte A. O destino agora é o **espaço de entrada** do Qwen, ou seja, os embeddings das 1000 palavras, com as 100 direções principais deles.
2. **Volta ao espaço de entrada completo:** soma-se a média e ajusta-se o comprimento ao comprimento médio dos embeddings. É a calibração de norma do StateBridge.
3. **Prompt**, com a mensagem no lugar de `▢`:
   ```
   Repeat each word.
   Word: apple
   Repeat: apple
   Word: violin
   Repeat: violin
   Word:▢
   Repeat:
   ```
4. **Medida:** o Qwen "escolhe" a palavra certa se ela tiver a maior probabilidade como próximo token entre 4 candidatas: a certa e 3 distratoras sorteadas uma vez, entre as palavras de teste. O acaso é 25%.
5. **Situações comparadas:**

   | Situação | O que é |
   |---|---|
   | **texto** | o embedding verdadeiro da palavra: o teto |
   | **texto em K** | o embedding verdadeiro reduzido às mesmas 100 direções: o teto de qualquer mensagem que passa por K |
   | **sem mensagem** | a média dos embeddings: o chão |
   | **giro** | a hipótese |
   | **deformação livre** | exploratório |
   | **embaralhado** | giro aprendido com pares trocados |
   | **giro aleatório** | rotação sorteada: mesma "forma geral", orientação errada. É o controle do Interlat |
   | **qwen→qwen** | o próprio Qwen, da camada principal para o espaço de entrada dele, pelo mesmo caminho: a pré-condição |

6. **Incerteza:** bootstrap sobre as palavras de teste, com 2000 reamostragens e intervalos de 99%. As diferenças são pareadas, palavra a palavra.

**Pré-condições.** "Texto" ≥ 90%, e "qwen→qwen" com IC inteiro acima de 25% em pelo menos 2 das 3 camadas. Se alguma falhar, o caminho de injeção não funciona nem dentro do mesmo modelo. Nesse caso a parte B é **inconclusiva**, seja qual for o resultado do Gemma.

**O Qwen "lê" numa camada se:**
- o giro tem IC inteiro acima de 25%;
- giro − embaralhado tem IC inteiro acima de 0;
- giro − giro aleatório tem IC inteiro acima de 0.

**H8b recebe apoio:** as pré-condições valem e o Qwen lê em pelo menos 2 das 3 camadas.

## Exploratório (não decide nada)

- a parte A em todas as camadas, pareadas por profundidade relativa;
- K = 25, 50 e 200;
- semelhança das distâncias **sem nenhum encaixe** (RSA: Spearman entre as matrizes 1 − cos das 500 palavras de teste, com nulo por permutação);
- a parte B saindo da camada de entrada do Gemma (embedding → embedding).

## Antes de medir: validação com dados artificiais

Mapas simulados com 1000 palavras, um espectro em lei de potência em 300 dimensões latentes, levados a 2304 e 1536 dimensões com ruído (3 níveis × 3 repetições):

| Mundo artificial | Deve sair como |
|---|---|
| o mesmo mapa, girado | mesmo formato |
| os eixos principais esticados de forma desigual (até 30×), depois girado | formatos diferentes |
| mapas independentes | sem relação |
| deformação leve (até 3×) | só informativo |

**Critério:** pelo menos 90% de acerto, e nenhum mundo deformado lido como "mesmo formato".

**Como o método chegou aqui.** A validação rodou três vezes antes deste texto. As duas primeiras falharam, e conto aqui por quê:

1. **A medida de formato era só o acerto do vizinho mais próximo.** Falhou: num mapa deformado, o giro ainda acerta 100% dos vizinhos, e os 9 mundos deformados foram lidos como "mesmo formato". O acerto mede **se** há encaixe, não **quanto** do formato se preserva. Por isso a medida de formato passou a ser a razão de R², e o acerto ficou só como prova de que estamos acima do acaso.
2. **A deformação artificial esticava direções sorteadas.** Em 300 dimensões, isso quase não muda o formato (g ≈ 0,9), porque cada eixo do mapa vira uma mistura de muitas direções e os esticões se compensam. A deformação passou a esticar os **eixos principais do próprio mapa**. Com isso, g ficou entre 0,46 e 0,65, abaixo do limite inicial de "formatos diferentes" (0,5) só no ruído mais baixo.
3. **O limite de "formatos diferentes" passou de g < 0,5 para g < 0,7.** "Mesmo formato" continuou em g ≥ 0,8. Resultado: **27/27**, nenhum mundo deformado lido como "mesmo formato" ([validacao-ponte.txt](validacao-ponte.txt)). A deformação leve sai como "mesmo formato" (g entre 0,85 e 0,93). Ou seja, a régua chama de "mesmo formato" o que é igual **a menos de esticões de até 3×**.

A parte B não tem validação artificial, porque depende do Qwen de verdade. O papel de controle fica com a pré-condição qwen→qwen.

## O que o resultado não decide

- **Mesmo formato:** os dois modelos organizam essas palavras com a mesma geometria, a menos de giro e escala, nas 100 direções principais. Não diz **qual** geometria é essa, nem se vale para frases, imagens ou outros modelos.
- **Formatos diferentes:** há uma correspondência (a deformação livre encaixa), mas cada modelo desenhou o seu mapa com proporções próprias, como "dialetos". Uma geometria compartilhada ainda poderia existir num nível que estas medidas não alcançam (não linear, ou fora das 100 direções).
- **H8b com apoio:** dá para mandar um pensamento entre famílias sem nada treinado, pelo menos no nível de uma palavra. Isso não diz se o Qwen "entende" mais do que a identidade da palavra.
- **H8b sem apoio, com a parte A em "mesmo formato":** o formato é comum, mas a porta de entrada do Qwen (os embeddings) pode estar longe demais das camadas do meio. O caminho seria entrar por uma camada intermediária do Qwen, numa emenda.
- **Pré-condição falhando:** é o método de injeção que falhou, não a hipótese.

## Passos

```
python ponte.py palavras  ../../dados/gutenberg palavras-ponte.json         # feito
python ponte.py sintetico                                                  # feito: validacao-ponte.txt
python ponte.py medir gemma palavras-ponte.json ../../dados/ponte/gemma.npz
python ponte.py medir qwen  palavras-ponte.json ../../dados/ponte/qwen.npz
python ponte.py formato  palavras-ponte.json ../../dados/ponte resultado-ponte-formato.json
python ponte.py leitura  palavras-ponte.json ../../dados/ponte resultado-ponte-leitura.json
```

## Emenda 1 (2026-12-10, depois da parte A, antes da parte B)

A varredura exploratória de K (25, 50, 200) saiu idêntica a K = 100, por um bug: o valor de K ficava fixo dentro de `base_pca` desde a definição da função. Corrigi para ler K na hora da chamada e rodei a parte A de novo. Os números principais (K = 100) são os mesmos, porque o cálculo é determinístico. Só o exploratório de K mudou. A parte B rodou depois da correção.

## Resultado (2026-12-10)

### Parte A: formato ([execucao-ponte-formato.log](execucao-ponte-formato.log), [resultado-ponte-formato.json](resultado-ponte-formato.json))

| Gemma → Qwen | acerto do giro | acerto da deformação livre | R² do giro | R² da deformação livre | g | rótulo |
|---|---|---|---|---|---|---|
| 6 → 6 | 99,2% [98,2; 100] | 99,2% | 0,607 | 0,648 | 0,94 [0,93; 0,94] | mesmo formato |
| 13 → 14 | 98,4% [96,8; 99,6] | 99,0% | 0,600 | 0,641 | 0,94 [0,93; 0,94] | mesmo formato |
| 20 → 22 | 97,8% [96,0; 99,2] | 98,2% | 0,542 | 0,597 | 0,91 [0,90; 0,91] | mesmo formato |

Embaralhado: entre 0,2% e 0,8% (acaso: 0,2%).

- **H8 (mesmo formato): apoio.**
- **H8' (formatos diferentes): sem apoio.**

### Parte B: leitura ([execucao-ponte-leitura.log](execucao-ponte-leitura.log), [resultado-ponte-leitura.json](resultado-ponte-leitura.json))

**Situações fixas:** texto 100%; texto em K 98,8%; sem mensagem 26,8% [21,6; 32,2].

| Camada do Gemma | giro | deformação livre | embaralhado | giro aleatório | qwen→qwen |
|---|---|---|---|---|---|
| 6 | 99,6% [98,8; 100] | 99,4% | 29,2% | 27,6% | 100% |
| 13 | 99,6% [98,6; 100] | 99,6% | 29,6% | 29,0% | 100% |
| 20 | 97,8% [96,0; 99,2] | 98,0% | 23,8% | 25,4% | 100% |

- **Pré-condições:** valem.
- **H8b (o Qwen lê): apoio** nas 3 camadas.

### Exploratório

- **Todas as camadas:** g fica entre 0,90 e 0,97 de ponta a ponta, sem tendência. A exceção é a última camada do Gemma (26 → 28), com g = 0,81. É a camada mais próxima da saída, onde cada modelo se prepara para o próprio vocabulário.
- **Sem nenhum encaixe (RSA):** as distâncias entre as 500 palavras têm correlação ρ ≈ 0,79 entre os dois modelos nas camadas principais, contra um nulo de 0,007.
- **K:** com menos direções, g sobe e o acerto cai. Com K = 25, g fica entre 0,94 e 0,96 e o acerto entre 83% e 94%. Com K = 200, g fica entre 0,92 e 0,96 e o acerto entre 99% e 100%. As direções principais são as mais compartilhadas.
- **Gemma camada 0 → entrada do Qwen:** 96,6%. Os embeddings de entrada, antes de qualquer processamento, já se encaixam por giro.

### Leitura

- **Calibração:** os valores de g (0,91 a 0,94) caem na faixa que a validação deu para a **deformação leve** (0,85 a 0,93), abaixo do "mesmo mapa girado" (≥ 0,96). A frase mais fiel é: **o mesmo formato, a menos de esticões leves**.
- **O que não é explicado:** o R² fica em torno de 0,6 até para a deformação livre. Cerca de 40% da posição de cada palavra num modelo não é prevista linearmente pelo outro. O formato compartilhado é o **esqueleto**: as direções principais. Cada modelo guarda, além dele, uma parte própria.
- **O que a parte B mostra:** a leitura funciona no nível da **identidade da palavra**. O Qwen reconhece qual palavra o Gemma estava "pensando", sem nenhum componente treinado, entrando pela porta de entrada (os embeddings). Este teste não diz se o Qwen recebe também o **contexto** ou nuances que não cabem numa palavra.
- **A pergunta seguinte:** mandar algo que não seja uma palavra pronta. Por exemplo, o pensamento do Gemma sobre "o oposto de *grande*" ou sobre uma frase inteira, e ver se o Qwen recupera o que nenhum token isolado carrega.
