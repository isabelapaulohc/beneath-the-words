# Pré-registro 10: o oposto de grande atravessa quando o Qwen lê pelo meio?

*Escrito em 2026-12-10, depois do resultado do [teste 9](preregistro-oposto.md) e antes de qualquer leitura deste teste. Os estados dos emissores já existem: são os do teste 9. Este teste muda só a forma de leitura.*

## De onde vem

No teste 9, o Gemma calculou "o oposto de *big*" (99% de acerto), e o pensamento dele, girado, foi entregue ao Qwen **pela porta de entrada** (os embeddings) com o pedido "repita". O teste ficou **inconclusivo**: nem o próprio Qwen, fazendo o mesmo caminho com o próprio pensamento, entregou *small* mais que *big*. A porta de entrada parece um **funil**: ela só aceita "palavras", e o pensamento "fim de frase, prestes a dizer *small*" não é uma palavra.

Duas coisas do teste 9 orientam este:
- A resposta **cresce com a profundidade** (H9a). Nas camadas finais, o Gemma girado entrega ao Qwen quase o mesmo que o Qwen entrega a si mesmo. O gargalo parecia estar na leitura, não na ponte.
- Existe um método conhecido de ler um estado escondido **injetando-o numa camada do meio** de um prompt de repetição: os "Patchscopes" (Ghandeharioun et al., 2024). Ele foi feito dentro do mesmo modelo.

**Não conta como evidência:** os resultados do teste 9, inclusive a curva por camada. Os itens, as candidatas, os estados e os pares são os mesmos. Muda só o lugar da injeção.

## Hipóteses

- **H10 (a resposta atravessa):** entregue numa camada do meio do Qwen, o pensamento do Gemma (camada 20, fim de "The opposite of big is") faz o Qwen escolher a **resposta** mais que o acaso e mais que o **gatilho**.
- **H10' (só o gatilho):** o Qwen escolhe o gatilho mais que o acaso e mais que a resposta.
- **H0:** indefinido.

## Material

- **Itens, candidatas e itens válidos:** idênticos ao teste 9 ([itens-oposto.json](itens-oposto.json)): 112 itens em 56 pares, 111 válidos (aqueles em que o próprio Gemma escolhe a resposta). Acaso = 25%.
- **Pensamento enviado:**
  - Gemma: camada 20, última posição de "The opposite of hot is cold. The opposite of up is down. The opposite of {gatilho} is";
  - Qwen, para os controles: camada 22, a mesma profundidade relativa.
  
  São os estados do teste 9 ([dados/ponte](../../dados/ponte)).
- **Prompt do receptor**, com um marcador "x" no lugar da palavra:
  ```
  Repeat each word.
  Word: apple
  Repeat: apple
  Word: violin
  Repeat: violin
  Word: x
  Repeat:
  ```
- **Injeção:** na **saída da camada A do Qwen**, a posição de "x" é substituída pela mensagem. Daí em diante o Qwen segue normalmente. Lê-se qual das 4 candidatas tem maior probabilidade como próxima palavra.
  - **Camadas A candidatas:** 4, 8 e 14, de 28.
  - Nas camadas abaixo de A, o Qwen ainda viu o "x", o que puxa para nenhuma das candidatas. Essa limitação é conhecida do método.
- **Encaixe Gemma → Qwen:** o giro do teste 8, agora com destino no **mapa da camada A do Qwen**, e não mais nos embeddings:
  - âncoras: as 936 palavras do teste 9;
  - K = 100 direções, Procrustes com escala global;
  - a média dos itens é trocada pela média das âncoras, como no teste 9;
  - de volta ao fluxo residual com a média das âncoras na camada A e a norma média delas.

## Situações

| Situação | O que é |
|---|---|
| **giro** | Gemma 20 → camada A do Qwen: a hipótese |
| **qwen recentrado** | o estado do próprio Qwen (camada 22, mesma posição), só com a média trocada e a norma da camada A. Sem K, sem giro. É a **pré-condição**: o método de leitura funciona com o pensamento do próprio Qwen? |
| **qwen em K** | o estado do próprio Qwen passando pelo mesmo caminho do Gemma: K direções, giro da camada 22 para a camada A. Mostra o que o caminho de K direções deixa passar |
| **deformação livre** | exploratório |
| **embaralhado** e **giro aleatório** | os controles dos testes 8 e 9 |
| **sem mensagem** | a média das âncoras, na camada 4: o chão |

**Incerteza:** bootstrap sobre os pares, com 2000 reamostragens e intervalos de 99%, igual ao teste 9. Os rótulos "carrega a resposta", "carrega o gatilho" e "indefinido" seguem as mesmas regras.

## Regra de decisão

1. **Pré-condição e escolha da camada principal.** Entre as camadas A = 4, 8 e 14, valem só aquelas em que **qwen recentrado** sai como "carrega a resposta". Se nenhuma vale, H10 e H10' são **inconclusivos**. Se alguma vale, a **camada principal** é a de maior resposta − gatilho em qwen recentrado.
   
   A escolha usa só o próprio Qwen, sem olhar o Gemma. Assim, a camada principal não é escolhida pelo resultado que se quer testar.
2. **H10 recebe apoio:** na camada principal, o giro sai como "carrega a resposta", e a resposta no giro supera o embaralhado e o giro aleatório (IC das diferenças pareadas inteiro acima de 0).
3. **H10' recebe apoio:** na camada principal, o giro sai como "carrega o gatilho".
4. **Exploratório:**
   - as três camadas A, com todas as situações;
   - a diferença giro − qwen em K: o Gemma girado entrega tanto quanto o próprio Qwen pelo mesmo caminho?
   - uma grade de camadas de origem do Gemma (6, 13, 16, 20, 23) × camadas de destino do Qwen (2, 4, 8, 14, 22), só com o giro.

## Uma proteção nova

No teste 9, a camada 0 gerou mensagens nulas, e o resultado "100%" foi um artefato. Agora o código **para com erro** se alguma mensagem for nula ou inválida, em vez de seguir com números sem sentido.

## O que o resultado não decide

- **H10 com apoio:** uma resposta que o Gemma calculou e não disse atravessa para o Qwen por um giro aprendido só com palavras soltas, sem nada treinado. Ainda assim é **uma** relação (opostos), com respostas de um token só.
- **H10' com apoio:** mesmo pelo meio, o que atravessa é o que estava escrito. Se qwen em K também carrega o gatilho, a perda é do caminho de K direções (o "esqueleto comum"), e o cálculo mora na parte própria de cada modelo.
- **Pré-condição falhando:** o método de leitura não lê nem o próprio Qwen. O próximo passo seria outro prompt de leitura, e não outra ponte.
- **Mistura:** como no teste 9, a mensagem pode carregar resposta e gatilho juntos. Os opostos ficam perto no mapa (teste 7).

## Passos

```
python meio.py leitura itens-oposto.json ../../dados/ponte resultado-meio.json
```

## Resultado (2026-12-10)

Fontes: [execucao-meio.log](execucao-meio.log) e [resultado-meio.json](resultado-meio.json). Itens válidos: 111. Acaso: 25%.

| Camada A do Qwen | giro: resposta | giro: gatilho | qwen recentrado: resposta | qwen recentrado: gatilho | qwen em K: resposta | qwen em K: gatilho |
|---|---|---|---|---|---|---|
| 4 | 33% [24; 43] | 59% [50; 68] | 32% [23; 42] | 49% [39; 59] | 28% | 65% |
| 8 | 31% [21; 39] | 52% [43; 62] | 48% [40; 56] | 46% [37; 54] | 30% | 54% |
| 14 | 33% [23; 44] | 58% [48; 68] | 41% [30; 53] | 54% [43; 65] | 34% | 58% |

**Sem mensagem** (camada 4): resposta 16%, gatilho 12%. A diferença até 100% vai para as distratoras.

- **Pré-condição: falhou.** Qwen recentrado sai "indefinido" nas três camadas. Mesmo com o pensamento do próprio Qwen entrando pelo meio, resposta e gatilho empatam. O melhor caso é a camada 8: 48% contra 46%. Pela regra, **H10 e H10' são inconclusivos**, e nenhuma camada principal foi escolhida.
- **O giro, pela regra de rótulos, sai "carrega o gatilho" nas três camadas.** Os controles não passam: a resposta no giro fica acima do embaralhado só na camada 8, e não fica acima do giro aleatório em nenhuma.

### Exploratório

- **O Gemma girado entrega o mesmo que o Qwen pelo mesmo caminho.** A diferença giro − qwen em K na resposta é de +5, +1 e −1 pontos, com intervalos entre ±10 e ±13. Essa é a terceira vez, depois dos testes 8 e 9, que a ponte entre modelos não perde nada em relação ao caminho dentro do mesmo modelo.
- **O que perde é o caminho de K direções.** Na camada 8, qwen recentrado (estado inteiro) dá 48% de resposta. Qwen em K (só as 100 direções do esqueleto comum) dá 30%. A parte da resposta que se perde está **fora** do esqueleto comum.
- **Grade de camadas do Gemma (origem) × camadas do Qwen (destino), só o giro:**
  - a camada de origem importa mais que a de destino;
  - **Gemma 16** é a origem com mais resposta: 38–42%, contra 44–49% de gatilho, quase um empate. É também o pico do teste 9 (43%);
  - Gemma 6 carrega sobretudo o gatilho: 64–72%;
  - o destino 22 achata tudo para perto do acaso: cerca de 27% de resposta e 36% de gatilho.

### Leitura

- **Duas leituras diferentes, o mesmo limite:** pela porta das palavras (teste 9) e pelo meio (este teste), o estado no fim de "The opposite of big is" nunca entrega a resposta à frente do gatilho, nem dentro do próprio modelo.
  - **Uma leitura possível:** nesses modelos pequenos, esse estado guarda *big* e *small* **juntos**, como um ponto entre os dois. É o que o teste 7 sugeria ao mostrar os opostos próximos. A escolha entre eles só aconteceria nas últimas camadas, na hora de falar.
  - **Outra leitura:** o método de leitura (escolher entre 4 numa tarefa de repetição) é cego para o que diferencia a resposta.
  
  Este teste não separa as duas.
- **Sobre a ponte:** os três testes apontam na mesma direção. O que passa pelo esqueleto comum (as 100 direções principais) passa **inteiro** de um modelo para o outro. O que fica de fora do esqueleto, que inclui parte da resposta calculada, não passa nem dentro do mesmo modelo por esse caminho.
- **A pergunta seguinte:** uma relação em que resposta e gatilho fiquem **longe** no mapa, como país → capital ("The capital of France is" → *Paris*). Assim a mistura deixa de esconder a resposta. A outra opção é aumentar K, para que o caminho guarde mais do que o esqueleto. Em qualquer caso, primeiro a pré-condição com o próprio Qwen.
