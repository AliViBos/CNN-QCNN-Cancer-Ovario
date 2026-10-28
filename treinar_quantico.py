"""
ETAPA 3 — Treina e avalia a QCNN (modelo totalmente quântico, 8 qubits).

As imagens são reduzidas para 16x16 em tons de cinza (256 pixels) para
caberem em 8 qubits via codificação por amplitude.

Uso:
    python treinar_quantico.py
    python treinar_quantico.py --epocas 40
"""

import argparse

from src import config
from src.avaliacao import avaliar_e_salvar
from src.dados import criar_dataloaders
from src.modelos.quantico import LADO_IMAGEM, QCNN
from src.treino import treinar


def main():
    parser = argparse.ArgumentParser(description="QCNN totalmente quântica")
    parser.add_argument("--epocas", type=int, default=30)
    # Taxa maior que a dos outros modelos: são poucos parâmetros (ângulos),
    # e passos maiores ajudam o circuito a sair do lugar.
    parser.add_argument("--lr", type=float, default=0.05, help="taxa de aprendizado")
    args = parser.parse_args()

    config.fixar_semente()
    treino, validacao, teste = criar_dataloaders(tamanho=LADO_IMAGEM, tons_de_cinza=True)

    modelo = QCNN()
    modelo, historico = treinar(modelo, treino, validacao, epocas=args.epocas, taxa_aprendizado=args.lr)
    avaliar_e_salvar(modelo, historico, validacao, teste, nome="quantico", titulo="QCNN quântica")


if __name__ == "__main__":
    main()
