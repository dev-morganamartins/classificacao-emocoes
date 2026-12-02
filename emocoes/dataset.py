"""Leitura de bases de faces rotuladas e extração de características em lote.

Formatos aceitos:
    * Pasta com subpastas por emoção (layout do FER-2013 no Kaggle):
          raiz/angry/*.png, raiz/happy/*.png ...   (nomes em inglês)
      ou com os nomes em português do projeto (raiz/alegria/*.png ...),
      que é o formato gravado pelo modo `calibrar`.
    * Arquivo fer2013.csv original (colunas emotion, pixels, Usage).
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from . import config
from .algebra import reflexao_horizontal, transformar_imagem
from .caracteristicas import extrair

EXTENSOES = {".png", ".jpg", ".jpeg", ".bmp", ".pgm"}


def _classe_da_pasta(nome: str) -> str | None:
    nome = nome.lower()
    if nome in config.EMOCOES:
        return nome
    return config.MAPA_FER_PASTAS.get(nome)


def carregar_pasta(raiz: str | Path, limite_por_classe: int | None = None) -> tuple[list[np.ndarray], list[str]]:
    """Lê imagens em cinza de raiz/<emoção>/*.png (nomes em inglês ou português).

    Subpastas que não correspondem a nenhuma emoção são ignoradas.
    Retorna (imagens, rótulos) com os rótulos já no nome do projeto.
    """
    raiz = Path(raiz)
    imagens, rotulos = [], []
    for sub in sorted(p for p in raiz.iterdir() if p.is_dir()):
        classe = _classe_da_pasta(sub.name)
        if classe is None:
            continue
        arquivos = sorted(f for f in sub.iterdir() if f.suffix.lower() in EXTENSOES)
        if limite_por_classe:
            arquivos = arquivos[:limite_por_classe]
        for arq in arquivos:
            img = cv2.imread(str(arq), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                imagens.append(img)
                rotulos.append(classe)
    return imagens, rotulos


def carregar_csv_fer(caminho: str | Path, uso: set[str] | None = None) -> tuple[list[np.ndarray], list[str]]:
    """uso: {"Training"}, {"PublicTest"}, {"PrivateTest"} ou None (todos)."""
    imagens, rotulos = [], []
    with open(caminho, newline="", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            if uso and linha.get("Usage") not in uso:
                continue
            px = np.array(linha["pixels"].split(), dtype=np.uint8).reshape(48, 48)
            imagens.append(px)
            rotulos.append(config.MAPA_FER_CSV[int(linha["emotion"])])
    return imagens, rotulos


def carregar(caminho: str | Path, uso: set[str] | None = None, limite_por_classe: int | None = None):
    """Carrega uma base escolhendo o leitor pelo tipo: .csv do FER-2013 ou pasta."""
    caminho = Path(caminho)
    if caminho.is_file() and caminho.suffix.lower() == ".csv":
        return carregar_csv_fer(caminho, uso)
    if caminho.is_dir():
        return carregar_pasta(caminho, limite_por_classe)
    raise FileNotFoundError(f"base não encontrada: {caminho}")


def espelhar(img: np.ndarray) -> np.ndarray:
    """Aumento de dados por reflexão: aplica a matriz homogênea
    T(W−1, 0)·diag(−1, 1, 1) com o warp por mapeamento inverso."""
    h, w = img.shape[:2]
    return transformar_imagem(img.astype(np.float64), reflexao_horizontal(w), (w, h))


def montar_matriz(imagens: list[np.ndarray], rotulos: list[str], emocoes: list[str],
                  aumentar: bool = True, verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Converte imagens em matriz X (n × 1764) e vetor de classes y."""
    indice = {e: i for i, e in enumerate(emocoes)}
    xs, ys = [], []
    total = len(imagens)
    for i, (img, rot) in enumerate(zip(imagens, rotulos)):
        if rot not in indice:
            continue
        xs.append(extrair(img))
        ys.append(indice[rot])
        if aumentar:
            xs.append(extrair(espelhar(img)))
            ys.append(indice[rot])
        if verbose and (i + 1) % 2000 == 0:
            print(f"  características: {i + 1}/{total} imagens")
    return np.array(xs), np.array(ys, dtype=np.int64)
