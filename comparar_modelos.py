"""
ETAPA 4 — Compara os modelos já treinados.

Lê resultados/<modelo>/metricas.json e gera:
    * resultados/comparacao.md   (tabela pronta para o relatório)
    * resultados/comparacao.png  (gráfico de barras)

Uso:
    python comparar_modelos.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config

MODELOS = {"classico": "CNN clássica", "hibrido": "CNN híbrida", "quantico": "QCNN quântica"}
METRICAS = {"acuracia": "Acurácia", "precisao": "Precisão", "recall": "Recall",
            "especificidade": "Especificidade", "f1": "F1-score", "auc_roc": "AUC-ROC"}


def main():
    # Carrega só os modelos que já foram treinados
    resultados = {}
    for chave, nome in MODELOS.items():
        arquivo = config.PASTA_RESULTADOS / chave / "metricas.json"
        if arquivo.exists():
            with open(arquivo, encoding="utf-8") as f:
                resultados[nome] = json.load(f)
    if not resultados:
        print("Nenhum resultado encontrado. Rode antes os scripts treinar_*.py")
        return

    # ---- Tabela em Markdown ----
    cabecalho = ["Modelo", *METRICAS.values(), "Limiar", "Acurácia (limiar 0,5)",
                 "Parâmetros", "Tempo de treino (s)"]
    linhas = ["| " + " | ".join(cabecalho) + " |", "|" + "---|" * len(cabecalho)]
    for nome, m in resultados.items():
        valores = [f"{m[k]:.2%}" if k != "auc_roc" else f"{m[k]:.3f}" for k in METRICAS]
        linhas.append(f"| {nome} | " + " | ".join(valores)
                      + f" | {m['limiar_decisao']:.3f} | {m['com_limiar_0.5']['acuracia']:.2%}"
                      + f" | {m['parametros_treinaveis']:,} | {m['tempo_treino_segundos']:.0f} |")
    tabela = "\n".join(linhas)
    (config.PASTA_RESULTADOS / "comparacao.md").write_text(tabela + "\n", encoding="utf-8")
    print(tabela)

    # ---- Gráfico de barras agrupadas ----
    x = np.arange(len(METRICAS))
    largura = 0.8 / len(resultados)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, (nome, m) in enumerate(resultados.items()):
        valores = [m[k] for k in METRICAS]
        barras = ax.bar(x + i * largura - 0.4 + largura / 2, valores, largura, label=nome)
        ax.bar_label(barras, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x, METRICAS.values())
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Valor no conjunto de teste")
    ax.set_title("Comparação: clássico x híbrido x quântico")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.PASTA_RESULTADOS / "comparacao.png", dpi=150)
    print(f"\nTabela e gráfico salvos em {config.PASTA_RESULTADOS}")


if __name__ == "__main__":
    main()
