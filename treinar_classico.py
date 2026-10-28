"""
ETAPA 1 — Treina e avalia a CNN clássica.

Uso (a partir da pasta CNN-QCNN-Cancer-Ovario):
    python treinar_classico.py
    python treinar_classico.py --epocas 30
"""

import argparse

from src import config
from src.avaliacao import avaliar_e_salvar
from src.dados import criar_dataloaders
from src.modelos.cnn_classica import CNNClassica
from src.treino import treinar


def main():
    parser = argparse.ArgumentParser(description="CNN clássica")
    parser.add_argument("--epocas", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3, help="taxa de aprendizado")
    args = parser.parse_args()

    config.fixar_semente()

    # Imagens coloridas 128x128 (a CNN clássica aguenta a imagem com bastante detalhe)
    treino, validacao, teste = criar_dataloaders(tamanho=128)
    print(f"Imagens -> treino: {len(treino.dataset)} | validação: {len(validacao.dataset)} | "
          f"teste: {len(teste.dataset)}")

    modelo = CNNClassica()
    modelo, historico = treinar(modelo, treino, validacao, epocas=args.epocas, taxa_aprendizado=args.lr)
    avaliar_e_salvar(modelo, historico, validacao, teste, nome="classico", titulo="CNN clássica")


if __name__ == "__main__":
    main()
