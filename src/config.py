"""
config.py — Configurações centrais do projeto.

Tudo que é "ajustável" (caminhos, tamanho de imagem, épocas, taxa de
aprendizado...) fica aqui. Assim, os três modelos (clássico, híbrido e
quântico) usam exatamente as mesmas regras e a comparação entre eles é justa.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
# RAIZ_PROJETO = pasta "CNN-QCNN-Cancer-Ovario" (um nível acima de src/)
RAIZ_PROJETO = Path(__file__).resolve().parent.parent

# O dataset fica FORA do repositório (imagens não vão para o GitHub).
# Estrutura esperada:  .../data/cancer/*.jpg  e  .../data/nao_cancer/*.jpg
# Se você mudar o dataset de lugar, basta definir a variável de ambiente
# DATASET_DIR ou alterar o caminho abaixo.
PASTA_DATASET = Path(os.environ.get(
    "DATASET_DIR",
    RAIZ_PROJETO.parent / "dataset_IC" / "dataset" / "Ovarian_cancer_histological" / "data",
))

# Onde salvar pesos, gráficos e métricas de cada modelo
PASTA_RESULTADOS = RAIZ_PROJETO / "resultados"

# Arquivo com a divisão treino/validação/teste. É gerado uma única vez e
# reaproveitado por todos os modelos (mesmas imagens de teste para todos).
ARQUIVO_DIVISAO = PASTA_RESULTADOS / "divisao_dados.json"

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
# Nome da pasta -> rótulo numérico. "cancer" = 1 porque é a classe positiva:
# precisão, recall e F1 são calculados em relação a ela.
CLASSES = {"nao_cancer": 0, "cancer": 1}
NOMES_CLASSES = ["Não câncer", "Câncer"]  # índice 0 e 1, usado nos gráficos

# ---------------------------------------------------------------------------
# Divisão dos dados (igual ao relatório parcial: 70% / 15% / 15%)
# ---------------------------------------------------------------------------
PROPORCAO_TREINO = 0.70
PROPORCAO_VALIDACAO = 0.15
PROPORCAO_TESTE = 0.15

# ---------------------------------------------------------------------------
# Reprodutibilidade
# ---------------------------------------------------------------------------
SEMENTE = 42


def fixar_semente(semente: int = SEMENTE) -> None:
    """Fixa as sementes aleatórias para que cada execução dê o mesmo resultado.

    Redes neurais usam aleatoriedade (pesos iniciais, embaralhamento dos
    dados, aumento de dados). Fixar a semente torna o experimento
    reproduzível — requisito importante em um trabalho científico.
    """
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
