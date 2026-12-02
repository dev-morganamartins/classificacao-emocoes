"""Pré-processamento da face e extração de características HOG.

HOG (Histogram of Oriented Gradients, Dalal & Triggs, 2005) descreve a forma
local da face — contornos de boca, olhos e sobrancelhas — pela distribuição
das direções do gradiente. É adequado para expressões faciais porque cada
emoção altera justamente a geometria dessas regiões.

Etapas (face 48×48):
    1. gradientes Gx, Gy por convolução com Sobel        (Álgebra Linear)
    2. magnitude e orientação sem sinal em [0, π)
    3. voto de cada pixel em 9 intervalos de orientação, com interpolação
       linear entre os dois intervalos vizinhos
    4. histograma por célula 6×6 calculado com IMAGENS INTEGRAIS — uma por
       intervalo de orientação (recorrência S(y,x), ver recorrencia.py)
    5. normalização L2-Hys em blocos de 2×2 células sobrepostos
Dimensão final: 7·7 blocos × 4 células × 9 intervalos = 1764.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import config
from .algebra import convoluir2d, equalizar_histograma, gradientes, kernel_gaussiano, magnitude_orientacao, para_uint8
from .recorrencia import imagem_integral

_KERNEL_SUAVIZACAO = kernel_gaussiano(3, config.SIGMA_SUAVIZACAO)


def preparar_face(face: np.ndarray) -> np.ndarray:
    """Normaliza uma face já recortada/alinhada (cinza, qualquer tamanho).

    redimensiona para 48×48 → equaliza histograma → filtro gaussiano 3×3.
    Retorna matriz float em [0, 1]. Usada igualmente no treino e na
    inferência, garantindo que o classificador veja dados da mesma forma.
    """
    face = np.asarray(face)
    if face.ndim == 3:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    lado = config.TAMANHO_FACE
    if face.shape != (lado, lado):
        face = cv2.resize(face, (lado, lado), interpolation=cv2.INTER_AREA)
    face = equalizar_histograma(para_uint8(face))
    face = convoluir2d(face.astype(np.float64), _KERNEL_SUAVIZACAO)
    return face / 255.0


def histogramas_celulas(img: np.ndarray, celula: int = config.HOG_CELULA, bins: int = config.HOG_BINS) -> np.ndarray:
    """Retorna tensor (n_cel_y, n_cel_x, bins) com o histograma de cada célula.

    Cada pixel vota com a magnitude do gradiente, dividida entre os dois
    intervalos de orientação mais próximos (interpolação linear). Os votos
    viram `bins` canais H×W; a soma de cada célula sai da imagem integral do
    canal com 4 acessos (inclusão-exclusão), sem laço por célula.
    """
    gx, gy = gradientes(img)
    mag, ang = magnitude_orientacao(gx, gy)

    # Centros dos intervalos em (k + 0.5)·π/bins. pos é a posição contínua.
    largura_bin = np.pi / bins
    pos = ang / largura_bin - 0.5
    b0 = np.floor(pos).astype(np.int64)
    frac = pos - b0
    b0 = np.mod(b0, bins)
    b1 = np.mod(b0 + 1, bins)

    h, w = img.shape
    canais = np.zeros((bins, h, w))
    for k in range(bins):
        canais[k] = mag * ((1.0 - frac) * (b0 == k) + frac * (b1 == k))

    # Imagem integral de cada canal → soma de cada célula em O(1)
    s = imagem_integral(canais)                       # (bins, h+1, w+1)
    ny, nx = h // celula, w // celula
    ys = np.arange(ny + 1) * celula
    xs = np.arange(nx + 1) * celula
    sc = s[:, ys][:, :, xs]                           # cantos das células
    cel = sc[:, 1:, 1:] - sc[:, :-1, 1:] - sc[:, 1:, :-1] + sc[:, :-1, :-1]
    return np.transpose(cel, (1, 2, 0))


def hog(img: np.ndarray, celula: int = config.HOG_CELULA, bins: int = config.HOG_BINS,
        bloco: int = config.HOG_BLOCO, eps: float = 1e-6) -> np.ndarray:
    """Vetor de características HOG com normalização L2-Hys por bloco.

    Blocos de `bloco`×`bloco` células, deslizando de uma célula em uma
    (sobrepostos). Cada bloco é normalizado em L2, saturado em 0,2 e
    renormalizado, o que torna o descritor robusto a variações de
    iluminação e contraste. Retorna o vetor 1D concatenado (1764 para 48×48).
    """
    cel = histogramas_celulas(img, celula, bins)
    janelas = np.lib.stride_tricks.sliding_window_view(cel, (bloco, bloco), axis=(0, 1))
    # janelas: (by, bx, bins, bloco, bloco) → um vetor por bloco
    v = janelas.reshape(janelas.shape[0], janelas.shape[1], -1)
    v = v / np.sqrt((v ** 2).sum(-1, keepdims=True) + eps ** 2)
    v = np.minimum(v, 0.2)                            # "Hys": limita picos
    v = v / np.sqrt((v ** 2).sum(-1, keepdims=True) + eps ** 2)
    return v.ravel()


def dimensao_hog(lado: int = config.TAMANHO_FACE) -> int:
    n = lado // config.HOG_CELULA - config.HOG_BLOCO + 1
    return n * n * config.HOG_BLOCO ** 2 * config.HOG_BINS


def extrair(face: np.ndarray) -> np.ndarray:
    """Atalho: face recortada → vetor de características."""
    return hog(preparar_face(face))


def visualizar_hog(img: np.ndarray, escala_px: int = 8) -> np.ndarray:
    """Desenha a orientação dominante de cada célula (para depuração/relatório).

    Em cada célula é traçado um segmento por intervalo, perpendicular ao
    gradiente (ou seja, na direção da borda), com intensidade proporcional ao voto.
    """
    # A subtração da imagem integral pode gerar −1e−15 por arredondamento.
    cel = np.clip(histogramas_celulas(img), 0.0, None)
    ny, nx, bins = cel.shape
    lado = config.HOG_CELULA * escala_px
    tela = np.zeros((ny * lado, nx * lado), np.float64)
    maximo = cel.max() + 1e-9
    for cy in range(ny):
        for cx in range(nx):
            centro = np.array([cx * lado + lado / 2, cy * lado + lado / 2])
            for k in range(bins):
                theta = (k + 0.5) * np.pi / bins + np.pi / 2  # direção da borda
                d = np.array([np.cos(theta), np.sin(theta)]) * lado * 0.45
                p1 = tuple(np.rint(centro - d).astype(int))
                p2 = tuple(np.rint(centro + d).astype(int))
                intensidade = np.sqrt(cel[cy, cx, k] / maximo)   # raiz realça votos fracos
                cv2.line(tela, p1, p2, float(intensidade), 1, cv2.LINE_AA)
    return para_uint8(np.clip(tela * 1.5, 0, 1) * 255)
