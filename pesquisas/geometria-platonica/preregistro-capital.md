# Pré-registro 11: país → capital. Uma resposta longe do gatilho atravessa do Gemma para o Qwen?

*Escrito em 2026-12-10, depois do resultado do [teste 10](preregistro-meio.md) e antes de qualquer medição deste teste nos modelos. Antes de escrever, rodaram só a montagem dos itens, que usa os tokenizadores sem passar texto pelos modelos ([log](execucao-capital-itens.log)), e um teste do código com estados inventados.*

## De onde vem

Nos testes 9 e 10, o Gemma calculava "o oposto de *big*". Nos dois, a pré-condição falhou: nem o próprio Qwen, lendo o próprio pensamento, separava *small* de *big*. Uma leitura possível é que, nesses modelos pequenos, o pensamento no fim de "The opposite of big is" é um ponto **entre** os dois, porque opostos ficam perto no mapa (teste 7). A escolha entre eles só aconteceria na hora de falar.

Este teste troca a relação por uma em que **a resposta não se parece com o gatilho**: país → capital. *France* e *Paris* têm relação, mas não são "quase a mesma palavra". Se a mistura era o que escondia a resposta, aqui ela deve aparecer, pelo menos dentro do próprio Qwen.

**Não conta como evidência:** os testes 8 a 10. O método de leitura é o do teste 10, sem mudanças: a injeção na camada do meio do Qwen.

## Hipóteses

- **H11 (a resposta atravessa):** o pensamento do Gemma (camada 20, fim de "The capital of France is") entregue numa camada do meio do Qwen faz o Qwen escolher a **resposta** (*Paris*) mais que o acaso, mais que o **gatilho** (*France*) e mais que **outra palavra do mesmo tipo** (outra capital).
- **H11' (só o gatilho):** o Qwen escolhe o gatilho mais que o acaso e mais que a resposta.
- **H0:** indefinido.

## Material

- **Pares:** 42 pares país–capital, de [capital.py](capital.py), todos com um token só nos dois modelos. Ficaram de fora:
  - capitais de duas palavras (Buenos Aires, Kuala Lumpur, Port-au-Prince);
  - nomes de país incompletos ou ambíguos (Czech, Korea);
  - uma capital disputada (Israel);
  - Tunísia/Túnis, quase a mesma palavra;
  - Japão/Tóquio e Egito/Cairo, que ficam nos exemplos dos prompts.
- **Dois sentidos, 84 itens.** Como nos opostos, isso equilibra palavras que o Qwen prefira por frequência:
  ```
  país→capital: The capital of Japan is Tokyo. The capital of Egypt is Cairo. The capital of {país} is
  capital→país: Tokyo is the capital of Japan. Cairo is the capital of Egypt. {capital} is the capital of
  ```
  O pensamento enviado é o estado na **última posição**.
- **Candidatas por item (mudança em relação aos testes 9 e 10):**
  - a resposta;
  - o gatilho;
  - **uma outra palavra do tipo da resposta** (outra capital, se a resposta é capital);
  - **uma outra palavra do tipo do gatilho**.
  
  Todas vêm de outros pares (semente 2026121011). Acaso = 25%. Escolher só pelo **tipo** ("é uma capital") dá no máximo 50% para a resposta. Por isso "carrega a resposta" agora também exige vencer a outra palavra do mesmo tipo.
- **Âncoras:** as 1000 palavras do teste 8. Nenhuma coincide com países, capitais ou exemplos (as do teste 8 são minúsculas e de livros antigos).
- **Leitura:** a do teste 10, sem mudanças.
  - **Prompt do receptor:** "Repeat each word…", com "x" no lugar da palavra.
  - **Injeção:** na saída da camada A do Qwen, com A = 4, 8 ou 14.
  - **Caminho do pensamento:** giro com K = 100 aprendido nas âncoras, do Gemma (camada 20) para o mapa da camada A do Qwen.
  - **Mesma posição no Qwen:** camada 22.
- **Recentrar:** a média dos itens é trocada pela média das âncoras **separadamente em cada sentido**, porque os dois prompts têm componentes comuns diferentes.

## Situações

São as mesmas do teste 10:

| Situação | O que é |
|---|---|
| **giro** | a hipótese |
| **qwen recentrado** | pré-condição e escolha da camada principal |
| **qwen em K** | o próprio Qwen pelo mesmo caminho de K direções |
| **deformação livre** | exploratório |
| **embaralhado** | controle |
| **giro aleatório** | controle |
| **sem mensagem** | o chão |

## Medidas e rótulos

**Por camada e situação:**
- a fração de resposta, de gatilho e de "mesmo tipo da resposta";
- as diferenças resposta − gatilho e resposta − mesmo tipo;
- bootstrap sobre os **pares** (os dois sentidos juntos), com 2000 reamostragens e intervalos de 99%.

| Condição | Rótulo |
|---|---|
| resposta com IC inteiro acima de 25%, **e** resposta − gatilho com IC inteiro acima de 0, **e** resposta − mesmo tipo com IC inteiro acima de 0 | **carrega a resposta** |
| gatilho com IC inteiro acima de 25% e resposta − gatilho com IC inteiro abaixo de 0 | **carrega o gatilho** |
| qualquer outro caso | **indefinido** |

**Itens válidos:** aqueles em que o próprio Gemma, escolhendo entre as mesmas 4 candidatas, prefere a resposta.

## Regra de decisão

Igual à do teste 10:

1. **Pré-condição:** pelo menos uma camada A em que qwen recentrado sai como "carrega a resposta". Se nenhuma, H11 e H11' são **inconclusivos**.
2. **Camada principal:** a de maior resposta − gatilho em qwen recentrado. É escolhida sem olhar o Gemma.
3. **H11 recebe apoio:** na camada principal, o giro sai como "carrega a resposta", e a resposta no giro supera o embaralhado e o giro aleatório (IC das diferenças pareadas inteiro acima de 0).
4. **H11' recebe apoio:** na camada principal, o giro sai como "carrega o gatilho".
5. **Exploratório:**
   - os dois sentidos separados;
   - giro − qwen em K;
   - a grade Gemma (6, 13, 16, 20, 23) × Qwen (2, 4, 8, 14, 22).

## O que o resultado não decide

- **Pré-condição passando aqui** (ela falhou nos testes 9 e 10): o limite dos testes anteriores era a mistura de opostos próximos, e não o método de leitura. Isso vale mesmo que H11 não tenha apoio.
- **H11 com apoio:** uma resposta calculada e não dita atravessa entre famílias por um giro aprendido só com palavras soltas, sem nada treinado. Mas é um **fato memorizado** (a capital), não uma conta nova. Não diz se um raciocínio de vários passos atravessaria.
- **Pré-condição passando e H11 sem apoio:** a resposta existe no pensamento do Qwen, mas a parte dela que importa fica **fora** do esqueleto comum de 100 direções. Para separar isso, olha-se qwen em K. Se qwen em K também falha, o gargalo é o esqueleto, não a ponte.
- **Pré-condição falhando de novo:** o método de leitura (escolher entre 4 numa tarefa de repetição) é o limite, e o próximo teste deve mudar a leitura, não a relação.

## Passos

```
python capital.py itens  palavras-ponte.json itens-capital.json           # feito
python capital.py medir gemma itens-capital.json ../../dados/ponte/capital-gemma.npz
python capital.py medir qwen  itens-capital.json ../../dados/ponte/capital-qwen.npz
python capital.py leitura itens-capital.json ../../dados/ponte resultado-capital.json
```

## Resultado (2026-12-10)

Fontes: [execucao-capital.log](execucao-capital.log) e [resultado-capital.json](resultado-capital.json).

**Os emissores calculam:** o Gemma e o Qwen escolhem a resposta em **100%** dos 84 itens. Todos os 84 itens, em 42 pares, são válidos.

As colunas mostram a porcentagem de escolhas por candidata: resposta, gatilho e **mesmo tipo** (outra palavra do tipo da resposta). Acaso = 25%.

| Camada A do Qwen | giro: resposta / gatilho / mesmo tipo | qwen recentrado: resposta / gatilho / mesmo tipo | qwen em K: resposta / gatilho / mesmo tipo |
|---|---|---|---|
| 4 | 17 / 31 / 32 | 24 / 31 / 25 | 21 / 27 / 33 |
| 8 | 19 / 29 / 29 | 25 / 32 / 23 | 21 / 26 / 32 |
| 14 | 18 / 30 / 26 | 26 / 35 / 17 | 19 / 31 / 24 |

**Sem mensagem** (camada 4): 21 / 23 / 32.

- **Pré-condição: falhou.** Qwen recentrado sai "indefinido" nas três camadas, com a resposta no acaso (24–26%). Pela regra, **H11 e H11' são inconclusivos**.
- **Tudo fica perto do acaso e do "sem mensagem":** o giro, os controles, o próprio Qwen e a grade inteira (Gemma 6–23 × Qwen 2–22, com a resposta entre 17% e 25%).
- **O que mais pesa:** diferente dos opostos (testes 9 e 10), aqui **nem o gatilho** atravessa com força. Nos opostos, qwen recentrado carregava o gatilho em 46–54% das vezes. Aqui, em 31–35%, pouco acima do "sem mensagem".

### Exploratório

- **Por sentido, no giro:** país→capital dá 7–14% de resposta, e capital→país dá 21–31%.
- **giro − qwen em K:** entre −5 e −1 pontos, com intervalos de cerca de ±10. Os dois ficam igualmente no acaso.

### Leitura

- **A pré-condição falhou pela terceira vez:** nos testes 9, 10 e 11, com duas formas de injeção e duas relações. Aqui, nem o que estava **escrito** (o gatilho) passou bem. O que o pré-registro previa para esse caso se confirma: **o limite é o método de leitura**, e não a relação nem a ponte.
- **Suspeitas, nenhuma testada aqui:**
  1. **Formato:** o prompt de leitura repete palavras minúsculas (*apple*, *violin*), e os itens são nomes próprios com maiúscula.
  2. **O recentrar por sentido:** dentro de um sentido, todas as respostas são do mesmo tipo (todas capitais). Tirar a média dos itens tira junto o componente "é uma capital", o que pode empobrecer a mensagem.
  3. **O tipo de estado:** o estado na última posição ("is", "of") é um estado de "prestes a dizer", que talvez a tarefa de "repetir" não saiba ler.
- **O próximo passo não deveria ser outra relação:** deveria ser **calibrar a leitura sozinha**, sem ponte, só com o próprio Qwen. Algumas formas de ler seriam testadas, por exemplo:
  - prompts de repetição com nomes próprios;
  - recentrar ou não;
  - injeção na última posição em vez de num marcador "x".
  
  A forma que passar a pré-condição seria então fixada e usada num teste com a ponte.
