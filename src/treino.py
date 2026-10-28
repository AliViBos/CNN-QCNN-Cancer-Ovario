"""
treino.py — Laço de treinamento genérico (serve para os três modelos).

Em cada ÉPOCA (uma passada completa pelas imagens de treino):
    para cada lote de imagens:
        1. forward  : o modelo faz a previsão
        2. loss     : mede o quanto errou (CrossEntropyLoss)
        3. backward : calcula o gradiente (para onde ajustar cada peso)
        4. step     : o otimizador Adam ajusta os pesos
    depois avalia no conjunto de VALIDAÇÃO (imagens que ele não usa para aprender)

Guardamos os pesos da época com MENOR loss de validação, e não os da última
época: assim, se o modelo começar a "decorar" o treino (overfitting) no final,
ficamos com a versão que generalizava melhor.
"""

import copy
import time

import torch
import torch.nn as nn


def _executar_epoca(modelo, loader, funcao_perda, otimizador=None):
    """Roda uma época. Com otimizador = treino; sem otimizador = só avaliação."""
    treinando = otimizador is not None
    modelo.train(treinando)  # liga/desliga Dropout e BatchNorm em modo treino

    perda_total, acertos, total = 0.0, 0, 0
    # torch.set_grad_enabled(False) economiza memória/tempo na validação
    with torch.set_grad_enabled(treinando):
        for imagens, rotulos in loader:
            saidas = modelo(imagens)                 # 1. forward
            perda = funcao_perda(saidas, rotulos)    # 2. loss

            if treinando:
                otimizador.zero_grad()               # limpa gradientes antigos
                perda.backward()                     # 3. backward
                otimizador.step()                    # 4. ajusta os pesos

            perda_total += perda.item() * len(rotulos)
            acertos += (saidas.argmax(dim=1) == rotulos).sum().item()
            total += len(rotulos)

    return perda_total / total, acertos / total


def treinar(modelo, loader_treino, loader_validacao, epocas=20, taxa_aprendizado=1e-3):
    """Treina o modelo e devolve (modelo com melhores pesos, histórico)."""
    # CrossEntropyLoss: perda padrão para classificação. Penaliza muito quando
    # o modelo está confiante e errado.
    funcao_perda = nn.CrossEntropyLoss()
    # Adam: otimizador que ajusta a "velocidade" de aprendizado de cada peso.
    otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa_aprendizado)

    historico = {"perda_treino": [], "perda_validacao": [], "acc_treino": [], "acc_validacao": []}
    melhor_perda = float("inf")
    melhores_pesos = copy.deepcopy(modelo.state_dict())
    inicio = time.time()

    for epoca in range(1, epocas + 1):
        perda_tr, acc_tr = _executar_epoca(modelo, loader_treino, funcao_perda, otimizador)
        perda_val, acc_val = _executar_epoca(modelo, loader_validacao, funcao_perda)

        historico["perda_treino"].append(perda_tr)
        historico["perda_validacao"].append(perda_val)
        historico["acc_treino"].append(acc_tr)
        historico["acc_validacao"].append(acc_val)

        marcador = ""
        if perda_val < melhor_perda:
            melhor_perda = perda_val
            melhores_pesos = copy.deepcopy(modelo.state_dict())
            marcador = "  <- melhor até agora"

        print(f"Época {epoca:3d}/{epocas} | "
              f"loss treino {perda_tr:.4f}  acc {acc_tr:.2%} | "
              f"loss val {perda_val:.4f}  acc {acc_val:.2%}{marcador}", flush=True)

    historico["tempo_treino_segundos"] = time.time() - inicio
    modelo.load_state_dict(melhores_pesos)  # volta para a melhor época
    return modelo, historico
