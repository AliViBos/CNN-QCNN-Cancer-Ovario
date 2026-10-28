"""
avaliacao.py — Métricas e gráficos no conjunto de TESTE.

Métricas (classe positiva = câncer):
    * Acurácia      : % de acertos no geral.
    * Precisão      : dos que o modelo disse "câncer", quantos eram mesmo câncer?
    * Recall        : dos que ERAM câncer, quantos o modelo encontrou?
                      (= sensibilidade; em medicina é a métrica mais crítica,
                      pois um falso negativo significa um câncer não detectado)
    * Especificidade: dos que NÃO eram câncer, quantos o modelo acertou?
    * F1-score      : média harmônica entre precisão e recall.
    * AUC-ROC       : capacidade de separar as classes em qualquer limiar
                      (1.0 = perfeito, 0.5 = chute).

O limiar de decisão (a partir de qual P(câncer) dizemos "câncer") é escolhido
no conjunto de validação e aplicado ao teste, igual para os três modelos.
"""

import json

import matplotlib
matplotlib.use("Agg")  # salva gráficos em arquivo sem abrir janela
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)

from src import config


@torch.no_grad()
def prever_probabilidades(modelo, loader):
    """Devolve rótulos verdadeiros e P(câncer) de cada imagem."""
    modelo.eval()
    verdadeiros, prob_cancer = [], []
    for imagens, rotulos in loader:
        probabilidades = torch.softmax(modelo(imagens), dim=1)
        verdadeiros += rotulos.tolist()
        prob_cancer += probabilidades[:, 1].tolist()
    return verdadeiros, prob_cancer


def aplicar_limiar(prob_cancer, limiar):
    """Classifica como câncer (1) quando P(câncer) >= limiar."""
    return [int(p >= limiar) for p in prob_cancer]


def escolher_limiar(verdadeiros, prob_cancer):
    """Escolhe o limiar de decisão pelo índice de Youden (máximo de recall + especificidade - 1).

    Por padrão um modelo diz "câncer" quando P(câncer) >= 0.5. Mas alguns
    modelos (principalmente o quântico) geram probabilidades "comprimidas"
    perto de 0.5: eles ORDENAM bem as imagens (AUC alta), mas o corte em 0.5
    fica no lugar errado. Escolhemos o corte no conjunto de VALIDAÇÃO e só
    depois aplicamos no teste. Escolher olhando para o teste seria trapaça.
    """
    fpr, tpr, limiares = roc_curve(verdadeiros, prob_cancer)
    melhor = (tpr - fpr).argmax()
    return float(min(limiares[melhor], 1.0))


def calcular_metricas(verdadeiros, previstos, prob_cancer):
    vn, fp, fn, vp = confusion_matrix(verdadeiros, previstos, labels=[0, 1]).ravel()
    return {
        "acuracia": accuracy_score(verdadeiros, previstos),
        "precisao": precision_score(verdadeiros, previstos, zero_division=0),
        "recall": recall_score(verdadeiros, previstos, zero_division=0),
        "especificidade": vn / (vn + fp) if (vn + fp) else 0.0,
        "f1": f1_score(verdadeiros, previstos, zero_division=0),
        "auc_roc": roc_auc_score(verdadeiros, prob_cancer),
        "matriz_confusao": {"VN": int(vn), "FP": int(fp), "FN": int(fn), "VP": int(vp)},
    }


def salvar_graficos(historico, verdadeiros, previstos, prob_cancer, pasta, titulo):
    """Gera curvas de loss/acurácia, matriz de confusão e curva ROC."""
    epocas = range(1, len(historico["perda_treino"]) + 1)

    # Curvas de aprendizado: se a loss de validação sobe enquanto a de treino
    # desce, é sinal de overfitting.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epocas, historico["perda_treino"], label="Treino")
    ax1.plot(epocas, historico["perda_validacao"], label="Validação")
    ax1.set(title="Loss por época", xlabel="Época", ylabel="Loss")
    ax1.legend()
    ax2.plot(epocas, historico["acc_treino"], label="Treino")
    ax2.plot(epocas, historico["acc_validacao"], label="Validação")
    ax2.set(title="Acurácia por época", xlabel="Época", ylabel="Acurácia")
    ax2.legend()
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(pasta / "curvas_treinamento.png", dpi=150)
    plt.close(fig)

    # Matriz de confusão: linhas = classe real, colunas = classe prevista
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        verdadeiros, previstos, display_labels=config.NOMES_CLASSES, cmap="Blues", ax=ax
    )
    ax.set(title=f"Matriz de confusão — {titulo}", xlabel="Previsto", ylabel="Real")
    fig.tight_layout()
    fig.savefig(pasta / "matriz_confusao.png", dpi=150)
    plt.close(fig)

    # Curva ROC
    fig, ax = plt.subplots(figsize=(5, 4.5))
    RocCurveDisplay.from_predictions(verdadeiros, prob_cancer, name=titulo, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Aleatório")
    ax.set(title="Curva ROC", xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos")
    ax.legend()
    fig.tight_layout()
    fig.savefig(pasta / "curva_roc.png", dpi=150)
    plt.close(fig)


def contar_parametros(modelo):
    """Total de parâmetros treináveis (ótimo para comparar o 'tamanho' dos modelos)."""
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def avaliar_e_salvar(modelo, historico, loader_validacao, loader_teste, nome, titulo):
    """Avalia no teste e salva pesos, métricas (JSON) e gráficos em resultados/<nome>/."""
    pasta = config.PASTA_RESULTADOS / nome
    pasta.mkdir(parents=True, exist_ok=True)

    # 1) Limiar de decisão escolhido na VALIDAÇÃO
    verdadeiros_val, prob_val = prever_probabilidades(modelo, loader_validacao)
    limiar = escolher_limiar(verdadeiros_val, prob_val)

    # 2) Métricas no TESTE com esse limiar (resultado principal)
    verdadeiros, prob_cancer = prever_probabilidades(modelo, loader_teste)
    previstos = aplicar_limiar(prob_cancer, limiar)
    metricas = calcular_metricas(verdadeiros, previstos, prob_cancer)
    metricas["limiar_decisao"] = limiar

    # 3) Por transparência, também guardamos o resultado com o limiar padrão 0.5
    metricas["com_limiar_0.5"] = calcular_metricas(
        verdadeiros, aplicar_limiar(prob_cancer, 0.5), prob_cancer
    )
    metricas["parametros_treinaveis"] = contar_parametros(modelo)
    metricas["tempo_treino_segundos"] = historico["tempo_treino_segundos"]
    metricas["epocas"] = len(historico["perda_treino"])

    torch.save(modelo.state_dict(), pasta / "modelo.pt")
    with open(pasta / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    with open(pasta / "historico.json", "w", encoding="utf-8") as f:
        json.dump(historico, f, indent=2)
    salvar_graficos(historico, verdadeiros, previstos, prob_cancer, pasta, titulo)

    mc = metricas["matriz_confusao"]
    print(f"\n===== Resultado no TESTE — {titulo} (limiar {limiar:.3f}, escolhido na validação) =====")
    for chave in ("acuracia", "precisao", "recall", "especificidade", "f1", "auc_roc"):
        print(f"{chave:>15}: {metricas[chave]:.4f}")
    print(f"{'matriz':>15}: VN={mc['VN']} FP={mc['FP']} FN={mc['FN']} VP={mc['VP']}")
    print(f"{'acc limiar 0.5':>15}: {metricas['com_limiar_0.5']['acuracia']:.4f}")
    print(f"{'parâmetros':>15}: {metricas['parametros_treinaveis']}")
    print(f"{'tempo treino':>15}: {metricas['tempo_treino_segundos']:.0f} s")
    print(f"Arquivos salvos em: {pasta}")
    return metricas
