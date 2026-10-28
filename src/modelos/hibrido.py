"""
hibrido.py — Rede neural HÍBRIDA quântico-clássica (inspirada no H-QNN).

    imagem -> [EXTRATOR CNN clássico] -> 64 números
           -> [Linear 64->4] (comprime para 4 números, 1 por qubit)
           -> [CIRCUITO QUÂNTICO VARIACIONAL de 4 qubits]
           -> 4 medições (valores entre -1 e +1)
           -> [Linear 4->2] -> câncer / não câncer

A parte clássica faz o "trabalho pesado" de ler a imagem (um computador
quântico atual não consegue receber uma imagem 128x128 inteira). A parte
quântica faz a decisão final, a partir do resumo de 4 números.

O circuito tem três etapas (padrão de todo circuito variacional):
    1. CODIFICAÇÃO (embedding): transforma números clássicos em estados
       quânticos. Aqui cada número vira um ângulo de rotação de um qubit.
    2. CAMADAS VARIACIONAIS: rotações com parâmetros TREINÁVEIS + portas CNOT
       que emaranham os qubits. Esses parâmetros fazem o papel dos "pesos" de
       uma rede neural e são ajustados pelo mesmo otimizador (Adam).
    3. MEDIÇÃO: mede o valor esperado de PauliZ em cada qubit (número em [-1, 1]).

O PennyLane faz a ponte com o PyTorch: `qml.qnn.TorchLayer` transforma o
circuito em uma camada comum do PyTorch, então o gradiente "atravessa" o
circuito quântico e o modelo inteiro é treinado de uma vez só.
"""

import math

import pennylane as qml
import torch
import torch.nn as nn

from src.modelos.cnn_classica import ExtratorCNN

N_QUBITS = 4
N_CAMADAS_QUANTICAS = 2

# "default.qubit" é um SIMULADOR de computador quântico que roda na CPU.
# Para rodar em hardware real (IBM, por exemplo) bastaria trocar o device.
dispositivo_quantico = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dispositivo_quantico, interface="torch", diff_method="backprop")
def circuito_variacional(inputs, pesos):
    """Circuito quântico variacional (VQC).

    inputs : 4 ângulos vindos da parte clássica (um por qubit)
    pesos  : parâmetros treináveis, formato [N_CAMADAS, N_QUBITS, 3]
    """
    # 1) Codificação por ângulo: aplica RY(inputs[i]) no qubit i
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")

    # 2) Camadas variacionais: em cada camada, cada qubit recebe uma rotação
    #    geral (3 ângulos treináveis) e depois CNOTs ligam os qubits em anel,
    #    criando emaranhamento.
    qml.StronglyEntanglingLayers(pesos, wires=range(N_QUBITS))

    # 3) Medição: valor esperado <Z> de cada qubit
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class CamadaQuantica(nn.Module):
    """Envolve o circuito como uma camada PyTorch treinável."""

    def __init__(self):
        super().__init__()
        formato_pesos = qml.StronglyEntanglingLayers.shape(
            n_layers=N_CAMADAS_QUANTICAS, n_wires=N_QUBITS
        )
        self.circuito = qml.qnn.TorchLayer(circuito_variacional, {"pesos": formato_pesos})

    def forward(self, x):
        return self.circuito(x)


class CNNHibrida(nn.Module):
    """Extrator CNN clássico + classificador quântico."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.extrator = ExtratorCNN()  # idêntico ao da CNN clássica

        # Comprime 64 características em 4 (uma por qubit)
        self.compressao = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(ExtratorCNN.TAMANHO_SAIDA, N_QUBITS),
        )
        self.camada_quantica = CamadaQuantica()

        # Converte as 4 medições quânticas em 2 notas (logits), uma por classe
        self.saida = nn.Linear(N_QUBITS, num_classes)

    def forward(self, x):
        caracteristicas = self.extrator(x)
        # tanh limita os valores em [-1, 1]; multiplicando por pi/2 viram
        # ângulos em [-pi/2, pi/2], uma faixa adequada para as rotações RY.
        angulos = torch.tanh(self.compressao(caracteristicas)) * (math.pi / 2)
        medicoes = self.camada_quantica(angulos)
        return self.saida(medicoes)
