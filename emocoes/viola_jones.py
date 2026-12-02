"""Detector de faces Viola-Jones reimplementado com NumPy.

O OpenCV traz um modelo de IA já treinado (haarcascade_frontalface_default.xml).
Este módulo LÊ esse modelo e executa a mesma inferência passo a passo, com a
imagem integral do projeto (recorrencia.imagem_integral), para que cada
decisão da IA possa ser explicada e conferida.

Como a IA decide se uma janela 24×24 contém um rosto
-----------------------------------------------------
1. Característica de Haar j: soma ponderada de 2 ou 3 retângulos,
       f_j(J) = Σ_r w_r · soma(J, r)
   (ex.: faixa dos olhos, mais escura, menos a faixa das bochechas). Cada soma
   sai da imagem integral em O(1) (Corolário 1 da Entrega 1).
2. Normalização por contraste: f_j ← f_j / σ_J, com
       σ_J = sqrt(A · Σx² − (Σx)²)   na região interna 22×22 da janela (A = 484).
3. Classificador fraco (stump, um "toco" de árvore de decisão):
       h_j(J) = a_j se f_j(J) < θ_j,  senão b_j          (θ, a, b aprendidos)
4. Estágio k (AdaBoost): soma os votos dos seus classificadores fracos,
       H_k(J) = Σ_j h_j(J) ;  a janela segue se H_k(J) ≥ T_k
5. Cascata: 25 estágios em sequência. A janela só é "rosto" se passar em todos.
   Os primeiros estágios são baratos (9, 16, 27 classificadores) e eliminam a
   maioria das janelas; os últimos são caros, mas veem poucas janelas.
6. Varredura: janelas em todas as posições (passo 2, ou 1 em escalas > 2) e em
   escalas s_k = 1,1^k da imagem; janelas aceitas vizinhas são agrupadas.

O que foi APRENDIDO no treino (feito pelos autores do OpenCV com AdaBoost):
quais retângulos usar, os pesos w_r, os limiares θ_j, T_k e os votos a_j, b_j.
O que é CALCULADO aqui: tudo o mais (somas, normalização, comparações).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .algebra import compor, escala, transformar_imagem, translacao
from .recorrencia import imagem_integral

JANELA = 24


# ---------------------------------------------------------------------------
# Leitura do modelo treinado
# ---------------------------------------------------------------------------
@dataclass
class Estagio:
    """Um estágio da cascata: classificadores fracos (stumps) e o limiar T_k."""

    limiar: float                    # T_k
    caracteristica: np.ndarray       # índice j da característica de cada classificador fraco
    theta: np.ndarray                # θ_j
    voto_menor: np.ndarray           # a_j (quando f < θ)
    voto_maior: np.ndarray           # b_j (quando f ≥ θ)


@dataclass
class CascataHaar:
    """Modelo Viola-Jones treinado (estágios + retângulos das características de Haar)."""

    estagios: list[Estagio]
    # Retângulos das características: até 3 por característica, (x, y, w, h, peso)
    retangulos: np.ndarray           # (n_carac, 3, 5); peso 0 = retângulo ausente

    @classmethod
    def carregar(cls, caminho: str | Path | None = None) -> "CascataHaar":
        """Lê o XML de cascata do OpenCV (padrão: haarcascade_frontalface_default.xml).

        Aceita apenas cascatas HAAR de janela 24×24, com stumps de um nó e
        sem características inclinadas — o formato do modelo frontal padrão.
        """
        caminho = caminho or (cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        cascata = ET.parse(str(caminho)).getroot().find("cascade")
        if cascata.find("featureType").text.strip() != "HAAR":
            raise ValueError("somente cascatas HAAR são suportadas")
        if int(cascata.find("width").text) != JANELA or int(cascata.find("height").text) != JANELA:
            raise ValueError("janela diferente de 24×24")
        estagios = []
        for est in cascata.find("stages"):
            idx, theta, a, b = [], [], [], []
            for fraco in est.find("weakClassifiers"):
                no = fraco.find("internalNodes").text.split()
                folhas = fraco.find("leafValues").text.split()
                if no[0] != "0" or no[1] != "-1":
                    raise ValueError("somente classificadores fracos de um nó (stumps)")
                idx.append(int(no[2]))
                theta.append(float(no[3]))
                a.append(float(folhas[0]))
                b.append(float(folhas[1]))
            estagios.append(Estagio(float(est.find("stageThreshold").text), np.array(idx), np.array(theta),
                                    np.array(a), np.array(b)))
        feats = cascata.find("features")
        ret = np.zeros((len(feats), 3, 5))
        for j, f in enumerate(feats):
            inclinada = f.find("tilted")
            if inclinada is not None and inclinada.text.strip() != "0":
                raise ValueError("características inclinadas não são suportadas")
            for r, rect in enumerate(f.find("rects")):
                ret[j, r] = [float(v) for v in rect.text.split()]
        return cls(estagios, ret)

    @property
    def total_fracos(self) -> int:
        return sum(len(e.theta) for e in self.estagios)


# ---------------------------------------------------------------------------
# Inferência
# ---------------------------------------------------------------------------
def _soma(s: np.ndarray, x: np.ndarray, y: np.ndarray, rx, ry, rw, rh) -> np.ndarray:
    """Soma do retângulo (x+rx, y+ry, rw, rh) para várias janelas: 4 acessos."""
    x0, y0 = x + rx, y + ry
    return s[y0 + rh, x0 + rw] - s[y0, x0 + rw] - s[y0 + rh, x0] + s[y0, x0]


def valores_caracteristica(cascata: CascataHaar, j: int, s: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """f_j = Σ_r w_r · soma(r) para cada janela (sem normalização)."""
    total = np.zeros(len(x))
    for rx, ry, rw, rh, w in cascata.retangulos[j]:
        if w != 0.0:
            total += w * _soma(s, x, y, int(rx), int(ry), int(rw), int(rh))
    return total


def fator_normalizacao(s: np.ndarray, s2: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1/σ, com σ = sqrt(A·Σx² − (Σx)²) na região 22×22 interna da janela."""
    area = (JANELA - 2) ** 2
    soma = _soma(s, x, y, 1, 1, JANELA - 2, JANELA - 2)
    soma2 = _soma(s2, x, y, 1, 1, JANELA - 2, JANELA - 2)
    nf = area * soma2 - soma ** 2
    nf = np.where(nf > 0, np.sqrt(np.maximum(nf, 0)), 1.0)
    return 1.0 / nf


@dataclass
class Rastro:
    """Por quanto cada janela passou (ou não) em cada estágio."""
    sobreviventes: list[int] = field(default_factory=list)   # janelas que ENTRARAM em cada estágio
    janelas_avaliadas: int = 0
    classificadores_avaliados: int = 0


def avaliar_janelas(cascata: CascataHaar, s, s2, x, y, rastro: Rastro | None = None,
                    devolver_somas: bool = False):
    """Roda a cascata em várias janelas de uma vez (vetorizado).

    Retorna o número de estágios em que cada janela passou (25 = rosto) e,
    opcionalmente, a soma H_k de cada estágio para cada janela.
    """
    n = len(x)
    passou = np.zeros(n, dtype=np.int64)
    ativos = np.arange(n)
    somas = np.full((n, len(cascata.estagios)), np.nan) if devolver_somas else None
    inv_sigma = fator_normalizacao(s, s2, x, y)
    for k, est in enumerate(cascata.estagios):
        if len(ativos) == 0:
            break
        if rastro is not None:
            if len(rastro.sobreviventes) <= k:
                rastro.sobreviventes.append(0)
            rastro.sobreviventes[k] += len(ativos)
            rastro.classificadores_avaliados += len(ativos) * len(est.theta)
        xa, ya, ia = x[ativos], y[ativos], inv_sigma[ativos]
        h = np.zeros(len(ativos))
        for j, theta, a, b in zip(est.caracteristica, est.theta, est.voto_menor, est.voto_maior):
            f = valores_caracteristica(cascata, j, s, xa, ya) * ia
            h += np.where(f < theta, a, b)
        if somas is not None:
            somas[ativos, k] = h
        aprovadas = h >= est.limiar
        passou[ativos[aprovadas]] += 1
        ativos = ativos[aprovadas]
    if rastro is not None:
        rastro.janelas_avaliadas += n
    return (passou, somas) if devolver_somas else passou


def reescalar(img: np.ndarray, fator: float) -> np.ndarray:
    """Reduz a imagem por `fator` com a matriz T(−½)·S(1/f)·T(½) (centro do pixel)."""
    h, w = img.shape
    nw, nh = int(round(w / fator)), int(round(h / fator))
    m = compor(translacao(-0.5, -0.5), escala(1.0 / fator), translacao(0.5, 0.5))
    return transformar_imagem(img, m, (nw, nh))


def agrupar(caixas: list[tuple[int, int, int, int]], min_vizinhos: int, eps: float = 0.2):
    """Agrupamento de caixas parecidas (mesma regra do cv2.groupRectangles).

    Caixas cujos 4 lados diferem menos de eps·(tamanho médio) são unidas por
    union-find; grupos com até `min_vizinhos` membros são descartados e os
    demais viram a caixa média. Retorna [(caixa, nº de vizinhos), ...].
    """
    n = len(caixas)
    pai = list(range(n))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    def parecidas(a, b):
        d = eps * (min(a[2], b[2]) + min(a[3], b[3])) * 0.5
        return (abs(a[0] - b[0]) <= d and abs(a[1] - b[1]) <= d and
                abs(a[0] + a[2] - b[0] - b[2]) <= d and abs(a[1] + a[3] - b[1] - b[3]) <= d)

    for i in range(n):
        for j in range(i + 1, n):
            if parecidas(caixas[i], caixas[j]):
                pai[raiz(i)] = raiz(j)
    grupos: dict[int, list] = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(caixas[i])
    medias = []
    for membros in grupos.values():
        if len(membros) <= min_vizinhos:
            continue
        m = np.mean(np.array(membros, dtype=np.float64), axis=0)
        medias.append((tuple(int(round(v)) for v in m), len(membros)))
    # descarta caixas pequenas contidas em caixas maiores com mais vizinhos
    finais = []
    for i, (a, na) in enumerate(medias):
        contida = False
        for j, (b, nb) in enumerate(medias):
            if i == j or nb < max(3, na):
                continue
            dx, dy = int(b[2] * eps), int(b[3] * eps)
            if (a[0] >= b[0] - dx and a[1] >= b[1] - dy and a[0] + a[2] <= b[0] + b[2] + dx
                    and a[1] + a[3] <= b[1] + b[3] + dy):
                contida = True
                break
        if not contida:
            finais.append((a, na))
    return finais


@dataclass
class ResultadoDeteccao:
    """Saída de `detectar`: caixas finais, vizinhos de cada uma, rastro e escalas usadas."""

    caixas: list[tuple[int, int, int, int]]
    vizinhos: list[int]
    rastro: Rastro
    escalas: list[float]


def detectar(cascata: CascataHaar, cinza_u8: np.ndarray, fator: float = 1.1, min_vizinhos: int = 5,
             tamanho_min: int = 48) -> ResultadoDeteccao:
    """Varredura multiescala completa (equivalente ao detectMultiScale).

    Em vez de aumentar a janela, reduz a IMAGEM pelo fator s_k = fator^k e
    mantém a janela 24×24; em cada escala calcula as integrais de I e de I²
    e roda a cascata em todas as posições. As janelas aprovadas voltam às
    coordenadas originais (× s_k) e são agrupadas por `agrupar`.
    tamanho_min: menor lado de face, em pixels, a procurar.
    """
    img = np.asarray(cinza_u8, dtype=np.float64)
    h, w = img.shape
    rastro = Rastro()
    brutas, escalas = [], []
    s_k = 1.0
    while True:
        lado = int(round(JANELA * s_k))
        if lado > min(w, h):
            break
        if lado >= tamanho_min:
            esc = reescalar(img, s_k) if s_k != 1.0 else img
            eh, ew = esc.shape
            passo = 1 if s_k > 2.0 else 2
            ys, xs = np.mgrid[0:eh - JANELA:passo, 0:ew - JANELA:passo]
            if xs.size:
                s = imagem_integral(esc)
                s2 = imagem_integral(esc ** 2)
                passou = avaliar_janelas(cascata, s, s2, xs.ravel(), ys.ravel(), rastro)
                for xx, yy in zip(xs.ravel()[passou == len(cascata.estagios)],
                                  ys.ravel()[passou == len(cascata.estagios)]):
                    brutas.append((int(round(xx * s_k)), int(round(yy * s_k)), lado, lado))
                escalas.append(s_k)
        s_k *= fator
    grupos = agrupar(brutas, min_vizinhos)
    grupos.sort(key=lambda g: g[0][2] * g[0][3], reverse=True)
    return ResultadoDeteccao([g[0] for g in grupos], [g[1] for g in grupos], rastro, escalas)


def explicar_janela(cascata: CascataHaar, janela24: np.ndarray) -> np.ndarray:
    """Somas H_k de cada estágio para UMA janela 24×24 (para relatórios)."""
    img = np.asarray(janela24, dtype=np.float64)
    s, s2 = imagem_integral(img), imagem_integral(img ** 2)
    _, somas = avaliar_janelas(cascata, s, s2, np.array([0]), np.array([0]), devolver_somas=True)
    return somas[0]


def desenhar_caracteristicas(cascata: CascataHaar, janela24: np.ndarray, estagio: int = 0,
                             quantas: int = 4, ampliacao: int = 12) -> np.ndarray:
    """Desenha as primeiras características de um estágio sobre a janela 24×24.

    Retângulos de peso negativo em azul, positivo em laranja.
    """
    base = cv2.resize(np.asarray(janela24, np.uint8), (JANELA * ampliacao, JANELA * ampliacao),
                      interpolation=cv2.INTER_NEAREST)
    paineis = []
    for j in cascata.estagios[estagio].caracteristica[:quantas]:
        img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        camada = img.copy()
        for rx, ry, rw, rh, w in cascata.retangulos[j]:
            if w == 0:
                continue
            cor = (200, 120, 40) if w < 0 else (40, 140, 240)
            p1 = (int(rx * ampliacao), int(ry * ampliacao))
            p2 = (int((rx + rw) * ampliacao) - 1, int((ry + rh) * ampliacao) - 1)
            cv2.rectangle(camada, p1, p2, cor, -1)
            cv2.rectangle(img, p1, p2, cor, 2)
        img = cv2.addWeighted(camada, 0.45, img, 0.55, 0)
        paineis.append(img)
    return np.hstack(paineis)
