"""
quantico.py — Rede Neural Convolucional QUÂNTICA (QCNN), sem camadas neurais clássicas.

Arquitetura baseada em Cong, Choi & Lukin (2019), "Quantum Convolutional
Neural Networks", Nature Physics.

    imagem 16x16 em tons de cinza (256 pixels)
      -> CODIFICAÇÃO POR AMPLITUDE em 8 qubits   (2^8 = 256 amplitudes)
      -> [convolução quântica -> pooling quântico]  8 -> 4 qubits
      -> [convolução quântica -> pooling quântico]  4 -> 2 qubits
      -> [convolução quântica -> pooling quântico]  2 -> 1 qubit
      -> MEDIÇÃO do último qubit: P(|0>) = não câncer, P(|1>) = câncer

Por que 16x16 em cinza? Um simulador clássico precisa de memória que dobra a
cada qubit adicionado. A codificação por amplitude guarda 2^n valores em n
qubits, então 256 pixels cabem em apenas 8 qubits. Uma imagem 128x128 colorida
(49.152 valores) exigiria 16 qubits e uma QCNN muito mais profunda. Essa
LIMITAÇÃO é, por si só, um resultado a discutir no relatório.

A única parte clássica é o pré-processamento (reduzir e converter a imagem).
Toda a "inteligência" treinável está nos 24 ângulos do circuito.

Analogia com a CNN clássica:
    * Convolução quântica: o MESMO bloco de 2 qubits (mesmos parâmetros) é
      aplicado em todos os pares vizinhos, como um filtro que desliza.
    * Pooling quântico: uma porta controlada "passa" a informação de um qubit
      para o vizinho e o primeiro deixa de ser usado. Reduz pela metade,
      como o MaxPool.
"""

import pennylane as qml
import torch
import torch.nn as nn

N_QUBITS = 8
LADO_IMAGEM = 16  # 16 x 16 = 256 = 2^8
N_NIVEIS = 3      # 8 -> 4 -> 2 -> 1 qubit
PARAMS_CONV = 6   # parâmetros do bloco de convolução (2 qubits)
PARAMS_POOL = 2   # parâmetros do bloco de pooling

dispositivo_quantico = qml.device("default.qubit", wires=N_QUBITS)


def bloco_convolucao(params, a, b):
    """Unitária treinável de 2 qubits (o "filtro" quântico).

    Rotações RY ajustáveis + duas CNOTs, que criam emaranhamento entre os
    qubits a e b (correlações que não têm equivalente clássico direto).
    """
    qml.RY(params[0], wires=a)
    qml.RY(params[1], wires=b)
    qml.CNOT(wires=[a, b])
    qml.RY(params[2], wires=a)
    qml.RY(params[3], wires=b)
    qml.CNOT(wires=[b, a])
    qml.RY(params[4], wires=a)
    qml.RY(params[5], wires=b)


def bloco_pooling(params, origem, destino):
    """Transfere informação do qubit `origem` para o `destino`.

    Rotações controladas: o que acontece no destino depende do estado da
    origem. Depois disso a origem não é mais usada (é "descartada").
    """
    qml.CRZ(params[0], wires=[origem, destino])
    qml.PauliX(wires=origem)
    qml.CRY(params[1], wires=[origem, destino])


def camada_convolucao(params, qubits):
    """Aplica o mesmo bloco em todos os pares vizinhos (como um filtro deslizante)."""
    if len(qubits) == 2:
        bloco_convolucao(params, qubits[0], qubits[1])
        return
    # pares pares (0,1),(2,3)... e depois pares ímpares (1,2),(3,4)... em anel
    for i in range(0, len(qubits), 2):
        bloco_convolucao(params, qubits[i], qubits[i + 1])
    for i in range(1, len(qubits), 2):
        bloco_convolucao(params, qubits[i], qubits[(i + 1) % len(qubits)])


def camada_pooling(params, qubits):
    """Reduz a quantidade de qubits pela metade; devolve os que continuam."""
    for i in range(0, len(qubits), 2):
        bloco_pooling(params, qubits[i], qubits[i + 1])
    return qubits[1::2]


@qml.qnode(dispositivo_quantico, interface="torch", diff_method="backprop")
def circuito_qcnn(inputs, pesos_conv, pesos_pool):
    # 1) Codificação por amplitude: os 256 pixels viram as amplitudes do
    #    estado quântico de 8 qubits (normalize=True garante soma dos
    #    quadrados = 1, exigência da mecânica quântica).
    qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), normalize=True)

    # 2) Três níveis de convolução + pooling: 8 -> 4 -> 2 -> 1 qubit
    qubits_ativos = list(range(N_QUBITS))
    for nivel in range(N_NIVEIS):
        camada_convolucao(pesos_conv[nivel], qubits_ativos)
        qubits_ativos = camada_pooling(pesos_pool[nivel], qubits_ativos)

    # 3) Medição do qubit restante: probabilidades [P(0), P(1)]
    return qml.probs(wires=qubits_ativos[0])


class QCNN(nn.Module):
    """Modelo totalmente quântico (apenas o circuito tem parâmetros treináveis)."""

    def __init__(self):
        super().__init__()
        formatos = {
            "pesos_conv": (N_NIVEIS, PARAMS_CONV),
            "pesos_pool": (N_NIVEIS, PARAMS_POOL),
        }
        self.circuito = qml.qnn.TorchLayer(circuito_qcnn, formatos)

    def forward(self, x):
        # [lote, 1, 16, 16] -> [lote, 256]
        x = x.flatten(start_dim=1)
        # Valor minúsculo evita um vetor todo-zero (que não pode ser normalizado)
        probabilidades = self.circuito(x + 1e-8)
        # Devolvemos log(probabilidade). Como as probabilidades já somam 1,
        # a CrossEntropyLoss usada nos outros modelos funciona igualzinho aqui.
        return torch.log(probabilidades.clamp_min(1e-9))
