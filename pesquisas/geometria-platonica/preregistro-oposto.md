# Pré-registro 9: o oposto de grande atravessa? O Qwen lê uma resposta que o Gemma calculou

*Escrito em 2026-12-10, depois do resultado do [teste 8](preregistro-ponte.md) e antes de qualquer medição deste teste nos modelos. Antes de escrever, rodou só a montagem dos itens, que usa os tokenizadores sem passar texto pelos modelos ([log](execucao-oposto-itens.log)).*

## De onde vem

No teste 8, um giro levou o pensamento do Gemma sobre uma **palavra** até o espaço de entrada do Qwen, e o Qwen reconheceu a palavra em 98–99,6% das vezes. Mas a palavra estava escrita no texto que o Gemma leu. O teste 8 não distingue entre duas leituras:
- o pensamento atravessa;
- só a identidade do token atravessa.

Aqui o Gemma lê **"The opposite of big is"**. A palavra *small* não está escrita em lugar nenhum. Se o Qwen, ao receber o estado do Gemma girado, escolher *small*, atravessou algo que o Gemma **calculou**. Se escolher *big*, atravessou só o que estava escrito.

**Não conta como evidência:**
- o resultado do teste 8;
- o fato, já conhecido, de que a resposta de um modelo aparece nas camadas finais antes de ser dita (o "logit lens").

A pergunta nova é se essa resposta ainda não dita sobrevive ao giro para **outro** modelo.

## Hipóteses

- **H9 (a resposta atravessa):** na camada 20 do Gemma, a mensagem girada faz o Qwen escolher a **resposta** (*small*) mais que o acaso e mais que o **gatilho** (*big*).
- **H9' (só o gatilho atravessa):** na camada 20, o Qwen escolhe o gatilho mais que o acaso e mais que a resposta.
- **H9a (a resposta aparece com a profundidade):** a fração de respostas é maior na camada 20 do Gemma do que na camada 6.
- **H0:** indefinido.

A camada 20 é a principal para H9 porque a resposta, se existe, deve estar formada nas camadas finais. A camada 6 está perto do começo, onde se espera o gatilho.

## Material

- **Modelos:** os mesmos do teste 8. Gemma 2 2B base e Qwen 2.5 1.5B base, float32.
- **Pares de opostos:** 56 pares, de [oposto.py](oposto.py), todos com um token só nos dois modelos:
  - os 20 pares do teste 7;
  - 36 novos: light/dark, true/false, good/bad, old/young, fast/slow, high/low, hard/soft, long/short, early/late, full/empty, war/peace, buy/sell, win/lose, push/pull, laugh/cry, friend/enemy, north/south, black/white, clean/dirty, happy/sad, right/wrong, first/last, top/bottom, question/answer, east/west, heaven/hell, thick/thin, deep/shallow, wet/dry, cheap/expensive, near/far, remember/forget, accept/refuse, lead/follow, teach/learn, asleep/awake.
  
  Cada par vira **2 itens**, a → b e b → a, num total de **112 itens**. Assim cada palavra aparece como resposta e como gatilho, o que equilibra palavras que o Qwen prefira por serem frequentes.
- **Prompt do emissor:**
  ```
  The opposite of hot is cold. The opposite of up is down. The opposite of {gatilho} is
  ```
  O pensamento enviado é o estado do fluxo residual **na última posição** ("is"), onde o modelo se prepara para dizer a resposta.
- **Encaixe:** o mesmo caminho da parte B do teste 8, com as mesmas representações de palavras ([dados/ponte](../../dados/ponte)):
  - **âncoras:** as 1000 palavras do teste 8, **menos** todas as palavras dos pares e dos exemplos. Sobram 936. Assim, nenhuma resposta nem gatilho entra no aprendizado do giro;
  - **K = 100** direções, giro com escala global (Procrustes), destino no espaço de entrada do Qwen, calibração de norma.
  - **Um passo novo:** antes do encaixe, a média dos 112 estados é trocada pela média das âncoras. O estado no fim do prompt tem um componente comum a todos os itens (o "fim de frase") que as âncoras, que são palavras, não têm. Sem essa troca, o giro levaria esse componente comum para uma palavra qualquer.
- **Receptor:** o prompt de repetição do teste 8, com a mensagem no lugar da palavra:
  ```
  Repeat each word.
  Word: apple
  Repeat: apple
  Word: violin
  Repeat: violin
  Word:▢
  Repeat:
  ```
- **Candidatas por item:** resposta, gatilho e 2 distratoras sorteadas entre as âncoras (semente 2026121009). O acaso é 25% para cada uma.
- **Camadas principais:** Gemma 6 → Qwen 6, 13 → 14, 20 → 22.

## Medidas

1. **Itens válidos:** aqueles em que **o próprio Gemma**, pelos próprios logits na mesma escolha entre 4, prefere a resposta. Só nesses existe uma resposta calculada para mandar. Os outros saem, e a contagem é relatada.
2. **Por camada e por situação:** fração de itens em que o Qwen escolhe a resposta, fração em que escolhe o gatilho, e a diferença resposta − gatilho.
3. **Situações:**
   - **giro:** a hipótese;
   - **deformação livre:** exploratório;
   - **embaralhado** e **giro aleatório:** os controles do teste 8;
   - **qwen→qwen:** o próprio Qwen lê o mesmo prompt, e o estado dele na mesma posição faz o mesmo caminho até a sua entrada. É a pré-condição.
4. **Incerteza:** bootstrap sobre os **pares** (os dois sentidos de um par ficam juntos), com 2000 reamostragens e intervalos de 99%. As diferenças são pareadas por item.

**Rótulo por camada e situação:**

| Condição | Rótulo |
|---|---|
| resposta com IC inteiro acima de 25% e resposta − gatilho com IC inteiro acima de 0 | **carrega a resposta** |
| gatilho com IC inteiro acima de 25% e resposta − gatilho com IC inteiro abaixo de 0 | **carrega o gatilho** |
| qualquer outro caso | **indefinido** |

**Controles numa camada:** a resposta no giro deve superar o embaralhado e o giro aleatório, com IC das diferenças pareadas inteiro acima de 0.

## Regra de decisão

- **Pré-condições:**
  - o Gemma escolhe a resposta em pelo menos 80% dos 112 itens;
  - qwen→qwen na camada 22 sai como "carrega a resposta".
  
  Se alguma falhar, o teste é **inconclusivo**. Ou o Gemma não calculou, ou o caminho de injeção não carrega respostas nem dentro do próprio Qwen.
- **H9 recebe apoio:** pré-condições valem, o giro na camada 20 do Gemma sai como "carrega a resposta" e os controles estão ok.
- **H9' recebe apoio:** pré-condições valem e o giro na camada 20 sai como "carrega o gatilho".
- **H9a recebe apoio:** a resposta na camada 20 menos a resposta na camada 6 (giro) tem IC inteiro acima de 0.
- **Exploratório:**
  - a curva resposta × gatilho em todas as 27 camadas do Gemma, ao lado da mesma curva qwen→qwen;
  - a deformação livre;
  - os itens que falham, um a um.

## O que o resultado não decide

- **H9 com apoio:** o Gemma calculou o oposto, e o resultado atravessa para outro modelo por um giro aprendido só com palavras soltas, sem nunca ter visto um oposto. Isso diz que o espaço onde a resposta "mora" antes de ser dita é o mesmo espaço compartilhado do teste 8. Não diz que **o raciocínio** atravessou, só o resultado dele.
- **H9' com apoio:** o que atravessa é o que estava escrito. O cálculo do Gemma, se existe naquele estado, fica fora do esqueleto comum, na parte "dialeto".
- **Indefinido com mistura:** a mensagem pode carregar resposta e gatilho ao mesmo tempo. Para os opostos isso é natural, porque no teste 7 *big* e *small* ficaram **perto** no mapa.
- **A tarefa de repetir é um funil:** ela obriga o Qwen a reduzir a mensagem a uma palavra. Nuances que não cabem numa palavra não seriam vistas aqui.

## Passos

```
python oposto.py itens  palavras-ponte.json itens-oposto.json           # feito
python oposto.py medir gemma itens-oposto.json ../../dados/ponte/oposto-gemma.npz
python oposto.py medir qwen  itens-oposto.json ../../dados/ponte/oposto-qwen.npz
python oposto.py leitura itens-oposto.json palavras-ponte.json ../../dados/ponte resultado-oposto.json
```

## Resultado (2026-12-10)

Fontes: [execucao-oposto.log](execucao-oposto.log) e [resultado-oposto.json](resultado-oposto.json).

**Os emissores calculam.** Escolhendo entre as 4 candidatas, o Gemma prefere a resposta em 99,1% dos itens e o Qwen em 98,2%. São 111 itens válidos, em 56 pares.

| Camada (Gemma → Qwen) | giro: resposta | giro: gatilho | rótulo | qwen→qwen: resposta | qwen→qwen: gatilho | rótulo qwen→qwen |
|---|---|---|---|---|---|---|
| 6 → 6 | 10,8% [4,5; 18,8] | 88,3% [80,9; 95,5] | carrega o gatilho | 6% | 91% | carrega o gatilho |
| 13 → 14 | 36,9% [27,7; 45,5] | 62,2% [53,6; 70,6] | carrega o gatilho | 17% | 79% | carrega o gatilho |
| 20 → 22 | 37,8% [28,2; 46,0] | 56,8% [49,1; 64,9] | carrega o gatilho | 39% | 58% | carrega o gatilho |

- **Pré-condição: falhou.** Na camada 22, qwen→qwen sai como "carrega o gatilho". Mesmo dentro do próprio Qwen, o caminho de injeção não entrega a resposta como a palavra mais escolhida. Pela regra, **H9 e H9' são inconclusivos**.
- **H9a (a resposta cresce com a profundidade): apoio.** A diferença entre a camada 20 e a 6 é de +27 pontos [17; 37]. Essa hipótese não depende da pré-condição.
- **Controles:** não passam pela regra. Na camada 20, a resposta no giro (37,8%) fica acima do embaralhado (26%) e do giro aleatório (23%), mas os intervalos das diferenças não ficam inteiros acima de 0.

### Exploratório

- **A curva:** a resposta sai de 8–16% nas camadas 3–8, chega a 43% na camada 16 e oscila entre 25% e 38% até o fim. Em nenhuma camada a resposta supera o gatilho.
- **Gemma → Qwen fica igual a Qwen → Qwen nas camadas finais:**
  - 20 → 22: 38% / 57% contra 39% / 58%;
  - 23 → 25: 31% / 58% contra 31% / 64%;
  - 25 → 27: 38% / 45% contra 36% / 58%.
  
  Nas camadas do meio, o giro do Gemma entrega **mais** resposta que o próprio Qwen. Por exemplo, Gemma 16: 43%, contra 17% no Qwen 17.
- **Camada 0, a resposta "1,00", é um artefato e não conta.** Na camada 0, o estado na última posição é o embedding do token "is", idêntico em todos os itens. Depois da troca de médias, ele vira um vetor nulo, e a injeção vira NaN (o aviso de divisão no log). A escolha "0" é o argmax de NaN, não uma leitura. Erro meu: o caso não estava previsto no código.

### Leitura

- **O que a regra permite dizer:** a pergunta "a resposta atravessa?" **não foi respondida**. A pré-condição mostra que o funil de leitura (entrar pelos embeddings e pedir uma repetição) puxa para a palavra **escrita** até dentro do próprio Qwen.
- **A diferença entre emissores praticamente some:** o que o Qwen recebe do Gemma girado é quase o mesmo que recebe de si mesmo. Nas camadas finais, o giro entre modelos não perde nada em relação ao caminho dentro do mesmo modelo. A limitação está no funil, não na ponte.
- **A resposta existe na mensagem e cresce com a profundidade:** isso é a H9a. Ela divide espaço com o gatilho. É o caso de "mistura" previsto, coerente com o teste 7, em que os opostos ficam perto.
- **A próxima pergunta:** trocar o funil. Uma opção é injetar a mensagem numa **camada do meio do Qwen**, e não na entrada. Outra é perguntar ao Qwen algo que não seja "repita": por exemplo, mostrar as 4 candidatas e perguntar qual delas está "no pensamento". Antes disso, a pré-condição qwen→qwen precisa passar.
