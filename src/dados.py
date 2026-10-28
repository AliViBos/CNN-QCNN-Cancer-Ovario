"""
dados.py — Carregamento, divisão e preparação das imagens.

Fluxo:
    1. listar_imagens()      -> encontra todos os .jpg e seus rótulos
    2. obter_divisao()       -> separa em treino / validação / teste (70/15/15)
    3. DatasetHistologico    -> carrega as imagens já redimensionadas na memória
    4. criar_dataloaders()   -> entrega os dados em lotes (batches) para o treino
"""

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from src import config


# ---------------------------------------------------------------------------
# 1. Listar imagens
# ---------------------------------------------------------------------------
def listar_imagens(pasta: Path = config.PASTA_DATASET):
    """Percorre as subpastas de classe e devolve (caminhos, rótulos).

    Imagens duplicadas (arquivos idênticos byte a byte) são descartadas.
    O dataset original tem 6 pares de duplicatas; se uma cópia caísse no
    treino e a outra no teste, o modelo seria "testado" numa imagem que já
    viu, inflando a acurácia (vazamento de dados / data leakage).
    """
    caminhos, rotulos, vistos, duplicadas = [], [], set(), []
    for nome_classe, rotulo in config.CLASSES.items():
        pasta_classe = pasta / nome_classe
        if not pasta_classe.is_dir():
            raise FileNotFoundError(
                f"Pasta não encontrada: {pasta_classe}\n"
                "Confira config.PASTA_DATASET ou a variável de ambiente DATASET_DIR."
            )
        for arquivo in sorted(pasta_classe.glob("*.jpg")):
            impressao_digital = hashlib.md5(arquivo.read_bytes()).hexdigest()
            if impressao_digital in vistos:
                duplicadas.append(arquivo.name)
                continue
            vistos.add(impressao_digital)
            caminhos.append(str(arquivo))
            rotulos.append(rotulo)

    if duplicadas:
        print(f"Aviso: {len(duplicadas)} imagens duplicadas ignoradas: {', '.join(duplicadas)}")
    return caminhos, rotulos


# ---------------------------------------------------------------------------
# 2. Divisão treino / validação / teste
# ---------------------------------------------------------------------------
def obter_divisao():
    """Gera (ou lê do disco) a divisão estratificada 70/15/15.

    - "Estratificada" = cada parte mantém a mesma proporção câncer/não câncer.
    - A divisão é salva em JSON na primeira vez. Os modelos híbrido e quântico
      leem o MESMO arquivo, então todos são testados nas mesmas imagens.
    - No JSON os caminhos ficam RELATIVOS à pasta do dataset (ex.:
      "cancer/OC(1).jpg"), para o arquivo funcionar em qualquer computador.
    """
    if not config.ARQUIVO_DIVISAO.exists():
        _gerar_divisao()

    with open(config.ARQUIVO_DIVISAO, encoding="utf-8") as f:
        divisao = json.load(f)
    # Converte de volta para caminhos completos neste computador
    for parte in divisao.values():
        parte["caminhos"] = [str(config.PASTA_DATASET / c) for c in parte["caminhos"]]
    return divisao


def _gerar_divisao():
    """Sorteia a divisão 70/15/15 e salva em config.ARQUIVO_DIVISAO."""

    caminhos, rotulos = listar_imagens()

    # Primeiro separa 70% treino e 30% "resto"...
    x_treino, x_resto, y_treino, y_resto = train_test_split(
        caminhos, rotulos,
        test_size=config.PROPORCAO_VALIDACAO + config.PROPORCAO_TESTE,
        stratify=rotulos, random_state=config.SEMENTE,
    )
    # ...depois divide o "resto" ao meio: 15% validação e 15% teste.
    x_val, x_teste, y_val, y_teste = train_test_split(
        x_resto, y_resto,
        test_size=config.PROPORCAO_TESTE / (config.PROPORCAO_VALIDACAO + config.PROPORCAO_TESTE),
        stratify=y_resto, random_state=config.SEMENTE,
    )

    def relativos(lista):
        return [Path(c).relative_to(config.PASTA_DATASET).as_posix() for c in lista]

    divisao = {
        "treino": {"caminhos": relativos(x_treino), "rotulos": y_treino},
        "validacao": {"caminhos": relativos(x_val), "rotulos": y_val},
        "teste": {"caminhos": relativos(x_teste), "rotulos": y_teste},
    }
    config.PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(config.ARQUIVO_DIVISAO, "w", encoding="utf-8") as f:
        json.dump(divisao, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 3. Dataset
# ---------------------------------------------------------------------------
class DatasetHistologico(Dataset):
    """Dataset PyTorch para as lâminas histopatológicas.

    Para acelerar o treino em CPU, cada imagem é aberta UMA vez, redimensionada
    e guardada na memória (são só ~1000 imagens, então cabe tranquilo).

    Parâmetros
    ----------
    tamanho : lado da imagem em pixels (ex.: 128 -> 128x128)
    tons_de_cinza : True converte para 1 canal (usado no modelo quântico puro)
    aumentar : True aplica "aumento de dados" (só no treino; ver abaixo)
    """

    def __init__(self, caminhos, rotulos, tamanho=128, tons_de_cinza=False, aumentar=False):
        self.rotulos = torch.tensor(rotulos, dtype=torch.long)
        modo = "L" if tons_de_cinza else "RGB"

        # Carrega e redimensiona tudo de uma vez -> tensor uint8 [N, C, H, W]
        imagens = []
        for caminho in caminhos:
            with Image.open(caminho) as img:
                img = img.convert(modo).resize((tamanho, tamanho), Image.BILINEAR)
                imagens.append(T.functional.pil_to_tensor(img))
        self.imagens = torch.stack(imagens)

        # Normalização: leva cada pixel de [0, 255] para aproximadamente [-1, 1].
        # Redes treinam melhor com valores pequenos e centrados em zero.
        canais = 1 if tons_de_cinza else 3
        normalizar = [
            T.ToDtype(torch.float32, scale=True),           # [0,255] -> [0,1]
            T.Normalize([0.5] * canais, [0.5] * canais),     # [0,1] -> [-1,1]
        ]

        if aumentar:
            # Aumento de dados (data augmentation): a cada época a rede vê
            # versões levemente diferentes das imagens. Em lâminas de tecido
            # não existe "lado certo", então espelhar e girar é válido.
            # Isso reduz o overfitting (decorar as imagens de treino).
            self.transformacao = T.Compose([
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
                T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                *normalizar,
            ])
        else:
            self.transformacao = T.Compose(normalizar)

    def __len__(self):
        return len(self.rotulos)

    def __getitem__(self, indice):
        return self.transformacao(self.imagens[indice]), self.rotulos[indice]


# ---------------------------------------------------------------------------
# 4. DataLoaders
# ---------------------------------------------------------------------------
def criar_dataloaders(tamanho=128, tons_de_cinza=False, tamanho_lote=32):
    """Cria os três DataLoaders (treino, validação, teste).

    O DataLoader entrega as imagens em lotes ("batches"): em vez de ajustar a
    rede imagem por imagem, ela vê 32 imagens, calcula o erro médio e só então
    atualiza os pesos. Isso é mais rápido e mais estável.
    """
    divisao = obter_divisao()

    def montar(parte, aumentar, embaralhar):
        ds = DatasetHistologico(
            divisao[parte]["caminhos"], divisao[parte]["rotulos"],
            tamanho=tamanho, tons_de_cinza=tons_de_cinza, aumentar=aumentar,
        )
        return DataLoader(ds, batch_size=tamanho_lote, shuffle=embaralhar)

    # Só o treino é embaralhado e aumentado. Validação e teste ficam "puros"
    # para medir o desempenho real.
    treino = montar("treino", aumentar=True, embaralhar=True)
    validacao = montar("validacao", aumentar=False, embaralhar=False)
    teste = montar("teste", aumentar=False, embaralhar=False)
    return treino, validacao, teste
