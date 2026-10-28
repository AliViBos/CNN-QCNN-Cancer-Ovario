# CNN x QCNN: Câncer de Ovário

Estudo da viabilidade do uso de Aprendizado de Máquina Quântico (AMQ) na detecção de câncer de ovário em imagens histopatológicas, comparando três modelos treinados e testados nas **mesmas** imagens:

| Modelo | Arquivo | Ideia |
|---|---|---|
| **CNN clássica** | `src/modelos/cnn_classica.py` | 3 blocos convolucionais + classificador totalmente conectado (PyTorch) |
| **CNN híbrida** | `src/modelos/hibrido.py` | O mesmo extrator CNN + classificador quântico variacional de 4 qubits (PennyLane) |
| **QCNN quântica** | `src/modelos/quantico.py` | Rede convolucional quântica de 8 qubits (Cong et al., 2019), sem camadas neurais clássicas |

Projeto de Iniciação Científica (PICTA, Senac São Paulo), por Alice Vitória Boschetti, com orientação do Prof. Jorge de Oliveira Echeimberg.

## Estrutura

```
CNN-QCNN-Cancer-Ovario/
├── src/
│   ├── config.py            # caminhos, classes, semente, proporções 70/15/15
│   ├── dados.py             # leitura, remoção de duplicatas, divisão, aumento de dados
│   ├── treino.py            # laço de treino genérico (Adam + CrossEntropy, melhor época)
│   ├── avaliacao.py         # métricas, matriz de confusão, ROC, gráficos
│   └── modelos/
│       ├── cnn_classica.py
│       ├── hibrido.py
│       └── quantico.py
├── treinar_classico.py      # ETAPA 1
├── treinar_hibrido.py       # ETAPA 2
├── treinar_quantico.py      # ETAPA 3
├── comparar_modelos.py      # ETAPA 4: tabela + gráfico comparativo
├── requirements.txt
├── docs/
│   ├── 01_guia_cnn_classica.md
│   ├── 02_guia_quantica_do_zero.md
│   └── 03_roteiro_relatorio_final.md
└── resultados/              # gerado automaticamente (métricas, gráficos, pesos)
```

## Dataset

987 imagens histopatológicas de ovário (481 câncer, 506 não câncer). 6 arquivos duplicados são descartados automaticamente, restando **981 imagens únicas**. As imagens ficam **fora** do repositório, em:

```
../dataset_IC/dataset/Ovarian_cancer_histological/data/{cancer,nao_cancer}/*.jpg
```
(Para outro local, altere `PASTA_DATASET` em `src/config.py` ou defina a variável de ambiente `DATASET_DIR`.)

## Como rodar (Windows, PowerShell)

```powershell
# 1. Ambiente (uma vez só), a partir da pasta acima do repositório
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\.venv\Scripts\python.exe -m pip install pennylane scikit-learn matplotlib pillow

# 2. Treinar e comparar (dentro de CNN-QCNN-Cancer-Ovario)
cd CNN-QCNN-Cancer-Ovario
..\.venv\Scripts\python.exe treinar_classico.py
..\.venv\Scripts\python.exe treinar_hibrido.py
..\.venv\Scripts\python.exe treinar_quantico.py
..\.venv\Scripts\python.exe comparar_modelos.py
```

Cada script salva em `resultados/<modelo>/`: `metricas.json`, `historico.json`, `curvas_treinamento.png`, `matriz_confusao.png`, `curva_roc.png` e `modelo.pt`.

## Resultados

Conjunto de teste: 148 imagens (73 câncer, 75 não câncer), igual para os três modelos. Limiar de decisão escolhido na validação (índice de Youden). CPU, semente 42.

| Modelo | Acurácia | Precisão | Recall | Especificidade | F1 | AUC | Acurácia (limiar 0,5) | Parâmetros | Treino |
|---|---|---|---|---|---|---|---|---|---|
| CNN clássica | 97,97% | 98,61% | 97,26% | 98,67% | 97,93% | 0,999 | 97,30% | 25.954 | 94 s |
| CNN híbrida | 97,97% | 98,61% | 97,26% | 98,67% | 97,93% | 0,998 | 97,97% | 24.102 | 104 s |
| QCNN quântica | 93,92% | 92,11% | 95,89% | 92,00% | 93,96% | 0,971 | 73,65% | **24** | 87 s |

Tabela e gráfico completos: `resultados/comparacao.md` e `resultados/comparacao.png`.

## Referências

- HAFEEZ, M. A.; MUNIR, A.; ULLAH, H. *H-QNN: A Hybrid Quantum–Classical Neural Network for Improved Binary Image Classification.* AI, 2024.
- CONG, I.; CHOI, S.; LUKIN, M. D. *Quantum Convolutional Neural Networks.* Nature Physics, 15, 1273–1278, 2019.
- BERGHOLM, V. et al. *PennyLane: Automatic differentiation of hybrid quantum-classical computations.* arXiv:1811.04968, 2018.
- MARI, A. et al. *Transfer learning in hybrid classical-quantum neural networks.* Quantum, 4, 340, 2020.
