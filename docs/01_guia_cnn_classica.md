# Guia 1: a CNN clássica, passo a passo

Este guia explica **o que cada arquivo faz e por quê**. Leia com o código aberto ao lado.

---

## 0. A ideia em uma frase

Mostramos ~690 lâminas com a resposta certa ("câncer" / "não câncer"). A rede faz um chute, mede o quanto errou e ajusta seus números internos (os **pesos**) para errar menos. Repetimos isso muitas vezes (**épocas**). No fim, testamos em ~150 lâminas que ela **nunca viu**. É esse teste que vale como resultado.

---

## 1. Os dados (`src/dados.py`)

### 1.1 Listar e limpar
`listar_imagens()` percorre `cancer/` (rótulo **1**) e `nao_cancer/` (rótulo **0**).
"Câncer" é a classe **positiva**, então precisão, recall e F1 são calculados em relação a ela.

O dataset tem **6 pares de imagens idênticas** (todas em `nao_cancer`). O código calcula uma "impressão digital" (hash MD5) de cada arquivo e descarta as cópias. Assim ficam **981 imagens únicas** (481 câncer + 500 não câncer).
> **Por que isso importa?** Se uma cópia fosse para o treino e a outra para o teste, o modelo seria avaliado numa imagem que já viu. Isso é *data leakage* (vazamento de dados) e infla a acurácia. Vale citar no relatório como cuidado metodológico.

### 1.2 Dividir em treino / validação / teste (70 / 15 / 15)
| Conjunto | Para que serve |
|---|---|
| **Treino** | A rede aprende com ele (ajusta os pesos). |
| **Validação** | Acompanhamos o desempenho a cada época e escolhemos a melhor época. A rede **não** aprende com ele. |
| **Teste** | Usado **uma única vez**, no final. É o número que vai para o relatório. |

A divisão é **estratificada** (mesma proporção de câncer em cada parte) e é **salva** em `resultados/divisao_dados.json`. Os três modelos leem esse mesmo arquivo, então **todos são testados exatamente nas mesmas imagens**. Sem isso, a comparação entre modelos não seria justa.

### 1.3 Pré-processamento
- **Redimensionar** para 128×128: as imagens originais são grandes; 128×128 mantém detalhe suficiente e treina rápido em CPU.
- **Normalizar** pixels de [0, 255] para [-1, 1]: redes aprendem melhor com números pequenos e centrados em zero.
- **Aumento de dados** (*data augmentation*), **só no treino**: espelhar, girar 90°/180°/270° e variar levemente brilho e contraste. Uma lâmina de tecido não tem "lado certo", então essas variações são realistas. Com isso a rede vê versões diferentes a cada época e **decora menos** (menos *overfitting*).

### 1.4 Lotes (batches)
O `DataLoader` entrega 32 imagens por vez. A rede calcula o erro médio das 32 e só então ajusta os pesos. É mais rápido e mais estável do que ajustar a cada imagem.

---

## 2. A arquitetura (`src/modelos/cnn_classica.py`)

```
Imagem [3 × 128 × 128]   (3 canais de cor: R, G, B)
   │
   ├─ Bloco 1: Conv 3→16  + BatchNorm + ReLU + MaxPool  → [16 × 64 × 64]
   ├─ Bloco 2: Conv 16→32 + BatchNorm + ReLU + MaxPool  → [32 × 32 × 32]
   ├─ Bloco 3: Conv 32→64 + BatchNorm + ReLU + MaxPool  → [64 × 16 × 16]
   ├─ Média global (AdaptiveAvgPool)                    → [64]   ← "resumo" da imagem
   │
   ├─ Dropout(0.3) → Linear 64→32 → ReLU → Linear 32→2
   ▼
[nota "não câncer", nota "câncer"]   → a maior vence
```

| Peça | O que faz | Analogia |
|---|---|---|
| **Convolução (Conv2d 3×3)** | Desliza pequenos filtros 3×3 pela imagem; cada filtro "acende" onde encontra um padrão. Os valores dos filtros são **aprendidos**. | Uma lupa procurando um tipo de detalhe. |
| **BatchNorm** | Normaliza as saídas de cada camada. | Deixa o treino estável. |
| **ReLU** | Zera valores negativos. Sem ela a rede seria só uma conta linear. | Um "interruptor". |
| **MaxPool 2×2** | Reduz a imagem pela metade, guardando o valor mais forte de cada região. | Tirar zoom mantendo o essencial. |
| **Média global** | Tira a média de cada um dos 64 mapas: vira um vetor de 64 números. | O resumo da imagem. |
| **Dropout** | Durante o treino, desliga 30% dos neurônios aleatoriamente. | Obriga a rede a não depender de um neurônio só. |
| **Linear** | Combina os 64 números em 2 notas finais (logits). | A decisão. |

**Importante:** separamos o modelo em `ExtratorCNN` (os 3 blocos) + `classificador`. O **modelo híbrido usa exatamente o mesmo `ExtratorCNN`** e só troca o classificador por um circuito quântico. Assim, qualquer diferença de desempenho vem da parte quântica.

---

## 3. O treino (`src/treino.py`)

Para cada época, para cada lote:
1. **Forward**: o modelo faz a previsão.
2. **Loss** (`CrossEntropyLoss`): mede o erro. Pune muito quando o modelo está confiante *e* errado.
3. **Backward**: o PyTorch calcula o **gradiente**, isto é, em que direção mexer cada peso para diminuir o erro.
4. **Step** (otimizador **Adam**): ajusta os pesos um pouquinho nessa direção. A *taxa de aprendizado* (`lr = 0.001`) é o tamanho desse passo.

Ao fim de cada época medimos a loss na **validação**. Guardamos os pesos da época com **menor loss de validação** (*checkpoint* do melhor modelo). Se no final a rede começar a decorar o treino, ficamos com a versão que generalizava melhor.

`modelo.train()` / `modelo.eval()`: liga/desliga o Dropout e muda o comportamento do BatchNorm. Na avaliação queremos a rede "inteira" e determinística.

---

## 4. A avaliação (`src/avaliacao.py`)

| Métrica | Pergunta que responde |
|---|---|
| **Acurácia** | Quantos % acertou no total? |
| **Precisão** | Dos que a rede disse "câncer", quantos eram câncer de verdade? |
| **Recall (sensibilidade)** | Dos que **eram** câncer, quantos a rede encontrou? **A mais crítica em medicina**, pois um falso negativo é um câncer não diagnosticado. |
| **Especificidade** | Dos saudáveis, quantos a rede acertou? |
| **F1-score** | Equilíbrio entre precisão e recall. |
| **AUC-ROC** | Capacidade de separar as classes em qualquer limiar (1 = perfeito, 0,5 = chute). |

**Matriz de confusão**: linhas = classe real, colunas = classe prevista.
- VP (verdadeiro positivo): câncer e a rede disse câncer.
- VN (verdadeiro negativo): saudável e a rede disse saudável.
- FP (falso positivo): saudável, mas a rede disse câncer (alarme falso).
- FN (falso negativo): câncer, mas a rede disse saudável (**o erro mais grave**).

Gráficos gerados em `resultados/classico/`:
- `curvas_treinamento.png`: loss e acurácia por época. Se a loss de validação **sobe** enquanto a de treino **desce**, é overfitting.
- `matriz_confusao.png`
- `curva_roc.png`

---

## 5. Como rodar

```bash
cd CNN-QCNN-Cancer-Ovario
..\.venv\Scripts\python.exe treinar_classico.py
```
Leva poucos minutos em CPU. Os resultados ficam em `resultados/classico/`.

---

## 6. Perguntas que a banca pode fazer (e respostas curtas)

- **Por que não usou um modelo pré-treinado (ResNet etc.)?** Para ter uma linha de base simples e controlada, e porque o extrator precisa ser idêntico ao do modelo híbrido.
- **Por que 128×128?** Equilíbrio entre detalhe e custo computacional em CPU.
- **Como evitou overfitting?** Aumento de dados, Dropout, BatchNorm e escolha da melhor época pela validação.
- **O resultado é confiável?** Foi medido em um conjunto de teste separado, estratificado e sem duplicatas. Uma limitação é o tamanho do dataset (981 imagens) e não sabermos se imagens de uma mesma paciente aparecem em conjuntos diferentes. Vale citar isso como limitação.
