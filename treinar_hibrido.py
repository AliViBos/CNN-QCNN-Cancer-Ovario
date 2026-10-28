"""
ETAPA 2 — Treina e avalia a rede HÍBRIDA (extrator CNN + circuito quântico de 4 qubits).

Usa as mesmas imagens (128x128, coloridas), a mesma divisão e o mesmo
otimizador da CNN clássica: a única diferença é o classificador quântico.

Uso:
    python treinar_hibrido.py
    python treinar_hibrido.py --epocas 30
"""

import argparse

from src import config
from src.avaliacao import avaliar_e_salvar
from src.dados import criar_dataloaders
from src.modelos.hibrido import CNNHibrida
from src.treino import treinar


def main():
    parser = argparse.ArgumentParser(description="CNN híbrida quântico-clássica")
    parser.add_argument("--epocas", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3, help="taxa de aprendizado")
    args = parser.parse_args()

    config.fixar_semente()
    treino, validacao, teste = criar_dataloaders(tamanho=128)

    modelo = CNNHibrida()
    modelo, historico = treinar(modelo, treino, validacao, epocas=args.epocas, taxa_aprendizado=args.lr)
    avaliar_e_salvar(modelo, historico, validacao, teste, nome="hibrido", titulo="CNN híbrida")


if __name__ == "__main__":
    main()
