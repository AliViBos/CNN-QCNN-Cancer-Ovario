# Guia 3: roteiro para o relatório final

Use a mesma estrutura do relatório parcial. Abaixo, o que **atualizar** em cada seção, com os números deste experimento (arquivos em `resultados/`).

> ⚠️ **Os números mudaram em relação ao relatório parcial** (lá: 97,32% com 149 imagens de teste). Use **somente** os números abaixo, que vêm desta implementação e podem ser reproduzidos rodando os scripts. Se quiser, explique em uma frase que o pipeline foi reestruturado (remoção de duplicatas, divisão fixa compartilhada entre os modelos, limiar calibrado na validação), o que alterou levemente os resultados.

---

## 5. Procedimentos metodológicos (o que acrescentar)

**Dados**
- 987 imagens; **6 duplicatas exatas removidas** (verificação por hash MD5) para evitar vazamento entre treino e teste → **981 imagens** (481 câncer, 500 não câncer).
- Divisão estratificada 70/15/15 → **686 treino / 147 validação / 148 teste**, salva em arquivo e **idêntica para os três modelos**.
- Aumento de dados no treino: espelhamentos, rotações de 90° e variação leve de brilho/contraste/saturação.

**Modelo clássico**: CNN com 3 blocos (Conv 3×3 → BatchNorm → ReLU → MaxPool; 16/32/64 filtros), pooling global, Dropout 0,3, camadas densas 64→32→2. Entrada 128×128 RGB. 25.954 parâmetros.

**Modelo híbrido**: mesmo extrator convolucional; camada densa 64→4 com ativação tanh·π/2; circuito quântico variacional de **4 qubits** (codificação por ângulo RY + 2 camadas `StronglyEntanglingLayers`, 24 parâmetros quânticos); medição ⟨Z⟩ em cada qubit; camada densa 4→2. Integração PennyLane–PyTorch via `TorchLayer`, treino ponta a ponta.

**Modelo quântico**: QCNN (Cong et al., 2019) de **8 qubits**. Imagem reduzida a 16×16 em tons de cinza (256 valores) e carregada por **codificação por amplitude**. Três níveis de convolução quântica (bloco de 2 qubits com 6 parâmetros, compartilhado entre pares vizinhos) e pooling quântico (rotações controladas CRZ/CRY), 8→4→2→1 qubit. Saída = probabilidades de medição do último qubit. **24 parâmetros** no total.

**Treino (todos)**: Adam, CrossEntropyLoss, lotes de 32, semente 42; 20 épocas (clássico e híbrido, lr = 10⁻³) e 30 épocas (QCNN, lr = 0,05). Pesos da época de menor loss de validação. Simulador `default.qubit` (PennyLane 0.45), PyTorch 2.14, CPU.

**Limiar de decisão**: escolhido no conjunto de validação pelo índice de Youden e aplicado ao teste; também reportamos o limiar padrão 0,5.

---

## 7. Resultados

| Modelo | Acurácia | Precisão | Recall | Especificidade | F1 | AUC | Acurácia (limiar 0,5) | Parâmetros | Tempo de treino |
|---|---|---|---|---|---|---|---|---|---|
| CNN clássica | 97,97% | 98,61% | 97,26% | 98,67% | 97,93% | 0,999 | 97,30% | 25.954 | 94 s |
| CNN híbrida | 97,97% | 98,61% | 97,26% | 98,67% | 97,93% | 0,998 | 97,97% | 24.102 | 104 s |
| QCNN quântica | 93,92% | 92,11% | 95,89% | 92,00% | 93,96% | 0,971 | 73,65% | 24 | 87 s |

Matrizes de confusão (teste, 148 imagens):
- Clássica e híbrida: VN = 74, FP = 1, FN = 2, VP = 71 (3 erros)
- QCNN: VN = 69, FP = 6, FN = 3, VP = 70 (9 erros)

**Figuras para inserir** (todas em `resultados/`):
- `comparacao.png`: barras comparando os três modelos
- `<modelo>/curvas_treinamento.png`, `<modelo>/matriz_confusao.png`, `<modelo>/curva_roc.png`

---

## Discussão (pontos para desenvolver em texto)

1. **Híbrido = clássico.** Trocar o classificador denso por um circuito de 4 qubits não piorou o desempenho: os dois erraram as mesmas 3 imagens. Com 148 imagens de teste, diferença de 1 ou 2 acertos **não é estatisticamente significativa**. Conclusão: o híbrido é **viável**, mas **não demonstra vantagem** aqui.
2. **QCNN: muito com pouco.** 93,9% com 24 parâmetros (cerca de mil vezes menos que a CNN), vendo imagens 16×16 em cinza. Mostra que o circuito consegue extrair informação discriminativa mesmo com codificação extremamente compacta.
3. **O papel do limiar.** A QCNN tinha AUC de 0,97, mas só 73,7% de acurácia com limiar 0,5: as probabilidades de saída do circuito ficam concentradas numa faixa estreita. Calibrar o limiar na validação recuperou o desempenho, um cuidado prático importante para modelos quânticos.
4. **Limitações**
   - Simulação clássica: custo cresce como 2ⁿ com o número de qubits; sem ruído de hardware real.
   - Codificação: a imagem precisa ser drasticamente reduzida (perda de cor e detalhe).
   - Dataset pequeno (981 imagens) e sem identificação de paciente: imagens da mesma paciente podem estar em treino e teste, o que pode deixar os resultados otimistas.
   - Execução única com uma semente; o ideal seria repetir com várias sementes ou com validação cruzada e reportar média ± desvio.
5. **Vantagem quântica.** Não foi observada vantagem de desempenho, o que está de acordo com a literatura atual para problemas de imagem em simuladores. A contribuição do trabalho é a **análise de viabilidade** e a comparação controlada.

## Conclusão (sugestão)

> Os três modelos foram implementados e avaliados sob as mesmas condições. O modelo híbrido igualou a CNN clássica (97,97% de acurácia), demonstrando que um classificador quântico variacional de 4 qubits pode substituir camadas densas sem perda de desempenho. O modelo totalmente quântico (QCNN de 8 qubits) atingiu 93,92% com apenas 24 parâmetros, evidenciando potencial de compactação, mas limitado pela necessidade de reduzir drasticamente as imagens para codificação. Conclui-se que o AMQ é tecnicamente viável para a tarefa, sem vantagem de desempenho no cenário atual de simulação, e que trabalhos futuros devem explorar hardware quântico real, mais qubits e esquemas de codificação mais eficientes.

## Trabalhos futuros
- Repetir com 5 sementes e reportar média ± desvio-padrão.
- Executar o híbrido em hardware real (IBM Quantum) ou em simulador com ruído.
- QCNN com mais qubits/canais de cor (ex.: 10 qubits = 32×32 em cinza).
- Avaliar estadiamento (multiclasse), que está no título do projeto.

## Referências a acrescentar
- CONG, I.; CHOI, S.; LUKIN, M. D. Quantum convolutional neural networks. *Nature Physics*, v. 15, p. 1273–1278, 2019.
- BERGHOLM, V. et al. PennyLane: automatic differentiation of hybrid quantum-classical computations. arXiv:1811.04968, 2018.
- MARI, A. et al. Transfer learning in hybrid classical-quantum neural networks. *Quantum*, v. 4, p. 340, 2020.
- YOUDEN, W. J. Index for rating diagnostic tests. *Cancer*, v. 3, n. 1, p. 32–35, 1950.
