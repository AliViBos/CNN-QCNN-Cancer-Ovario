# Guia 2: Machine Learning Quântico do zero até o seu código

Você não precisa dominar mecânica quântica para entender este projeto. Precisa de **6 conceitos**. Cada seção abaixo termina mostrando **onde aquilo aparece no seu código**.

> Ordem sugerida: leia as seções 1 a 6 (cerca de 1h). Depois abra `src/modelos/hibrido.py` e `src/modelos/quantico.py` e releia os comentários. No fim há uma trilha curta do PennyLane Codebook para aprofundar quando der tempo.

---

## 1. O qubit

Um bit clássico é **0 ou 1**. Um **qubit** pode estar numa **superposição** dos dois:

$$|\psi\rangle = \alpha|0\rangle + \beta|1\rangle, \qquad |\alpha|^2 + |\beta|^2 = 1$$

- α e β são **amplitudes**.
- Ao **medir**, o qubit "escolhe" 0 com probabilidade |α|² ou 1 com probabilidade |β|². A superposição se desfaz.

Uma imagem mental útil: o qubit é uma **seta numa esfera** (esfera de Bloch). Polo norte = |0⟩, polo sul = |1⟩, qualquer outro ponto = superposição.

**No seu código:** cada qubit começa em |0⟩ (polo norte).

---

## 2. Portas quânticas = rotações

Uma **porta** muda o estado do qubit. As que você usa:

| Porta | O que faz |
|---|---|
| `RY(θ)` | Gira a seta do qubit por um ângulo θ em torno do eixo Y. Com θ = 0 nada muda; com θ = π, \|0⟩ vira \|1⟩; no meio, superposição. |
| `RZ(θ)`, `RX(θ)` | Mesma ideia, em torno dos eixos Z e X. |
| `PauliX` | O "NOT" quântico: troca \|0⟩ e \|1⟩. |
| `CNOT` | Porta de **2 qubits**: inverte o segundo qubit *se* o primeiro for \|1⟩. |
| `CRZ(θ)`, `CRY(θ)` | Rotação **controlada**: só gira o segundo qubit se o primeiro for \|1⟩. |

**A ideia-chave do QML:** se a porta é `RY(θ)` e θ é um número que **podemos ajustar**, então θ funciona exatamente como um **peso** de rede neural.

---

## 3. Emaranhamento

Quando aplicamos `CNOT` em dois qubits em superposição, eles ficam **emaranhados**: o estado de um passa a depender do outro, e não dá mais para descrevê-los separadamente. É uma forma de **correlação** que não existe em computação clássica, e é parte do que se espera que dê "poder extra" aos modelos quânticos.

**No seu código:** as `CNOT` dentro de `StronglyEntanglingLayers` (híbrido) e de `bloco_convolucao` (QCNN).

---

## 4. Medição e valor esperado

Ao final do circuito medimos os qubits. Duas formas aparecem no projeto:

- **Valor esperado ⟨Z⟩** (`qml.expval(qml.PauliZ(i))`): um número entre **-1 e +1**. +1 significa "certamente \|0⟩", -1 "certamente \|1⟩", 0 "meio a meio". Funciona como a **saída de um neurônio**. *(Usado no híbrido.)*
- **Probabilidades** (`qml.probs`): \[P(0), P(1)\]. *(Usado na QCNN: P(1) = probabilidade de câncer.)*

> Num computador quântico real, a medição é repetida milhares de vezes (*shots*) para estimar essas médias. No simulador `default.qubit` o valor é calculado exatamente.

---

## 5. Codificação (embedding): como colocar dados num qubit?

Este é **o maior gargalo do QML**. Os dados são clássicos (pixels) e precisam virar estados quânticos.

| Codificação | Como funciona | Capacidade | Onde usamos |
|---|---|---|---|
| **Por ângulo** (`AngleEmbedding`) | Cada número vira o ângulo de um `RY` num qubit. | **n números → n qubits** | Híbrido: 4 números → 4 qubits |
| **Por amplitude** (`AmplitudeEmbedding`) | Os números (normalizados) viram as amplitudes do estado. | **2ⁿ números → n qubits** | QCNN: 256 pixels → 8 qubits |

Por isso a imagem precisa ser **muito reduzida** antes de entrar num circuito. Uma imagem 128×128 colorida tem 49.152 valores, o que exigiria 49.152 qubits por ângulo ou 16 qubits por amplitude (com um circuito enorme). Simular *n* qubits num computador clássico custa memória proporcional a 2ⁿ. **Essa limitação é um resultado legítimo da sua pesquisa**, não uma falha.

---

## 6. Circuito variacional = "rede neural quântica"

Juntando tudo, todo modelo de QML que você vai ler tem **3 partes**:

```
 dados clássicos ──► [1. CODIFICAÇÃO] ──► [2. CAMADAS COM ÂNGULOS TREINÁVEIS θ] ──► [3. MEDIÇÃO] ──► previsão
                                                     ▲                                    │
                                                     └──── otimizador (Adam) ajusta θ ◄───┘ loss
```

Isso se chama **Circuito Quântico Variacional (VQC)** ou **Quantum Neural Network (QNN)**. O treino é **igual ao da CNN**: calcula a loss, calcula o gradiente em relação aos ângulos θ, e o Adam ajusta.

**Como o PennyLane faz isso:**
```python
dev = qml.device("default.qubit", wires=4)          # simulador de 4 qubits

@qml.qnode(dev, interface="torch")                   # vira uma função "diferenciável"
def circuito(inputs, pesos):
    qml.AngleEmbedding(inputs, wires=range(4))       # 1. codificação
    qml.StronglyEntanglingLayers(pesos, wires=range(4))  # 2. camadas treináveis
    return [qml.expval(qml.PauliZ(i)) for i in range(4)] # 3. medição

camada = qml.qnn.TorchLayer(circuito, {"pesos": (2, 4, 3)})  # agora é uma camada do PyTorch!
```
O `TorchLayer` é a peça mágica: o circuito vira uma camada como `nn.Linear`, e o PyTorch treina tudo junto.

---

## 7. Os seus dois modelos quânticos

### 7.1 Híbrido (`src/modelos/hibrido.py`): **sim, vale fazer, e é o mais importante**

No relatório parcial você prometeu o híbrido. Ele é **possível, viável e é a ponte natural** entre o clássico e o quântico (é exatamente a proposta do artigo H-QNN que você citou).

```
Imagem 128×128 ─► ExtratorCNN (o MESMO da CNN clássica) ─► 64 números
               ─► Linear 64→4 ─► tanh × π/2 (vira ângulos)
               ─► Circuito: AngleEmbedding + 2 StronglyEntanglingLayers (4 qubits)
               ─► 4 valores ⟨Z⟩ ─► Linear 4→2 ─► câncer / não câncer
```
- A CNN faz o que faz bem: **ler a imagem**.
- O circuito quântico faz a **decisão final**, num espaço de 4 qubits.
- Experimento controlado: a única diferença em relação à CNN clássica é o classificador.
- Parâmetros quânticos: 2 camadas × 4 qubits × 3 ângulos = **24 ângulos**.

### 7.2 Totalmente quântico (`src/modelos/quantico.py`): QCNN

Baseado em *Cong, Choi & Lukin (2019), Quantum Convolutional Neural Networks, Nature Physics*. É a versão quântica de uma CNN, e casa com o nome do seu repositório ("CNN-QCNN").

```
Imagem 16×16 cinza (256 px) ─► AmplitudeEmbedding em 8 qubits
  ─► Convolução quântica (mesmo bloco de 2 qubits em todos os pares vizinhos) ─► Pooling 8→4
  ─► Convolução quântica ─► Pooling 4→2
  ─► Convolução quântica ─► Pooling 2→1
  ─► probs do último qubit = [P(não câncer), P(câncer)]
```
| CNN clássica | QCNN |
|---|---|
| Filtro 3×3 que desliza pela imagem | Bloco de 2 qubits (mesmos ângulos) aplicado em todos os pares vizinhos |
| MaxPool reduz a imagem pela metade | Pooling quântico: porta controlada passa a informação de um qubit ao vizinho e descarta o primeiro |
| Milhares de pesos | **24 ângulos** no total |

**O que aconteceu na prática:** a QCNN chegou a **93,9%** de acurácia com **apenas 24 parâmetros** (a CNN clássica tem 25.954), vendo uma imagem de 16×16 em cinza. Ela fica abaixo dos outros dois (~98%), o que é esperado: perde cor e detalhe (a coloração H&E importa na histologia) e tem pouquíssimos parâmetros.

**Detalhe importante, o limiar de decisão:** com o corte padrão (câncer se P ≥ 0,5) a QCNN acertava só 73,7%, porque suas probabilidades saem "comprimidas". Mas a **AUC era 0,971**, ou seja, ela **ordenava** bem as imagens e só o ponto de corte estava errado. Por isso o código escolhe o limiar **no conjunto de validação** (índice de Youden: maximiza recall + especificidade) e só depois aplica no teste. O mesmo procedimento é aplicado aos três modelos. Ambos os números ficam salvos em `metricas.json`, e vale mostrar os dois no relatório.

O título da sua IC é *"Estudo da viabilidade"*. Mostrar com dados até onde o QML puro chega, e por quê (codificação, número de qubits, simulação), **é** a conclusão científica.

---

## 8. O que dizer sobre "vantagem quântica"

Cuidado com a frase do README antigo, *"comprovação da superioridade"*. Com simuladores e poucos qubits, **não é esperado** que o quântico supere o clássico, e a literatura atual concorda. Uma formulação defensável para a banca:

> "O modelo híbrido igualou a CNN clássica (97,97% de acurácia) substituindo o classificador por um circuito quântico de 4 qubits. O modelo totalmente quântico (QCNN de 8 qubits, 24 parâmetros) atingiu 93,92%, ficando abaixo dos demais, mas com cerca de mil vezes menos parâmetros. Não foi observada vantagem quântica de desempenho; os resultados indicam viabilidade técnica, com limitações ligadas à codificação dos dados e ao número de qubits simuláveis."

---

## 9. Trilha mínima do PennyLane Codebook (para depois da entrega)

Em https://pennylane.ai/codebook, nesta ordem:
1. **Introduction to Quantum Computing**: *All about qubits*, *Quantum circuits*, *Unitary matrices*
2. **Single-Qubit Gates**: *X and H*, *It's just a phase*, *From a different angle* (RX, RY, RZ)
3. **Circuits with Many Qubits**: *Multiple qubits*, *All tied up* (CNOT e emaranhamento)

E dois tutoriais (demos) que são praticamente o seu projeto:
- *Quantum transfer learning* (híbrido CNN + circuito): https://pennylane.ai/qml/demos/tutorial_quantum_transfer_learning
- *Turning quantum nodes into Torch Layers* (o `TorchLayer`): https://pennylane.ai/qml/demos/tutorial_qnn_module_torch
