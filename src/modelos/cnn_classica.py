"""
cnn_classica.py — Rede Neural Convolucional (CNN) clássica, construída do zero.

Ideia geral de uma CNN:
    imagem -> [EXTRATOR DE CARACTERÍSTICAS] -> vetor de números -> [CLASSIFICADOR] -> câncer / não câncer

    * O extrator (camadas convolucionais) aprende sozinho "o que olhar":
      nos primeiros blocos, bordas e cores; nos últimos, padrões mais
      complexos como formato e densidade dos núcleos celulares.
    * O classificador (camadas totalmente conectadas) usa esse resumo
      para decidir a classe.

Separar o modelo nessas duas partes é proposital: o modelo HÍBRIDO reutiliza
exatamente o mesmo extrator e troca apenas o classificador por um circuito
quântico. Assim, a única diferença entre os dois é a parte quântica.
"""

import torch.nn as nn


def bloco_convolucional(canais_entrada, canais_saida):
    """Um bloco = Convolução -> BatchNorm -> ReLU -> MaxPool.

    - Conv2d (3x3): desliza pequenos "filtros" pela imagem procurando padrões.
      Cada filtro gera um "mapa de características".
    - BatchNorm2d: normaliza as saídas, deixando o treino mais estável e rápido.
    - ReLU: função de ativação (zera valores negativos). Sem ela a rede seria
      apenas uma conta linear e não aprenderia padrões complexos.
    - MaxPool2d (2x2): reduz a imagem pela metade, mantendo o valor mais forte
      de cada região. Diminui o custo e torna a rede tolerante a pequenos
      deslocamentos.
    """
    return nn.Sequential(
        nn.Conv2d(canais_entrada, canais_saida, kernel_size=3, padding=1),
        nn.BatchNorm2d(canais_saida),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class ExtratorCNN(nn.Module):
    """Três blocos convolucionais: 3 -> 16 -> 32 -> 64 canais.

    Com entrada 128x128 as dimensões ficam:
        [3, 128, 128] -> [16, 64, 64] -> [32, 32, 32] -> [64, 16, 16]
    No fim, o AdaptiveAvgPool tira a média de cada um dos 64 mapas,
    resultando em um vetor de 64 números que "resume" a imagem.
    """

    TAMANHO_SAIDA = 64

    def __init__(self):
        super().__init__()
        self.blocos = nn.Sequential(
            bloco_convolucional(3, 16),
            bloco_convolucional(16, 32),
            bloco_convolucional(32, 64),
        )
        self.media_global = nn.AdaptiveAvgPool2d(1)  # [64, 16, 16] -> [64, 1, 1]
        self.achatar = nn.Flatten()                  # [64, 1, 1]   -> [64]

    def forward(self, x):
        return self.achatar(self.media_global(self.blocos(x)))


class CNNClassica(nn.Module):
    """Modelo clássico completo = extrator + classificador totalmente conectado."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.extrator = ExtratorCNN()
        self.classificador = nn.Sequential(
            # Dropout desliga 30% dos neurônios aleatoriamente durante o treino,
            # forçando a rede a não depender de um único neurônio (evita overfitting).
            nn.Dropout(0.3),
            nn.Linear(ExtratorCNN.TAMANHO_SAIDA, 32),
            nn.ReLU(inplace=True),
            # Saída: 2 números ("logits"), um por classe. O maior vence.
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        caracteristicas = self.extrator(x)
        return self.classificador(caracteristicas)
