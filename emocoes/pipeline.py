"""Pipeline completo: quadro BGR → faces → alinhamento → características → emoção.

    ┌────────┐   ┌────────┐   ┌─────────────┐   ┌───────────┐   ┌──────────┐   ┌─────┐   ┌──────────┐
    │ quadro │ → │ cinza  │ → │ Viola-Jones │ → │ olhos +   │ → │ preparar │ → │ HOG │ → │ PCA +    │ → P̂_t
    │  BGR   │   │ (w·p)  │   │ (faces)     │   │ warp afim │   │ 48×48    │   │     │   │ softmax  │
    └────────┘   └────────┘   └─────────────┘   └───────────┘   └──────────┘   └─────┘   └──────────┘

A detecção usa os classificadores em cascata de Haar que acompanham o
OpenCV (Viola & Jones, 2001). Eles avaliam características retangulares em
O(1) graças à imagem integral — a mesma recorrência de recorrencia.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .algebra import compor, escala, para_cinza, para_uint8, rotacao, transformar_imagem, translacao
from .caracteristicas import hog, preparar_face
from .modelo import ModeloEmocoes
from .recorrencia import SuavizadorExponencial


@dataclass
class ResultadoFace:
    """Resultado de uma face num quadro: caixa, olhos, matriz de alinhamento,
    face 48×48 e (se houver modelo) as probabilidades por emoção."""

    caixa: tuple[int, int, int, int]              # x, y, largura, altura
    olhos: tuple[np.ndarray, np.ndarray] | None   # centros (esquerdo, direito) na imagem
    matriz: np.ndarray                            # M 3×3: imagem → face 48×48
    face: np.ndarray                              # face alinhada (uint8 48×48)
    probabilidades: np.ndarray | None = None      # já suavizadas no tempo
    emocoes: list[str] = field(default_factory=list)

    @property
    def indice(self) -> int | None:
        return None if self.probabilidades is None else int(np.argmax(self.probabilidades))

    @property
    def emocao(self) -> str | None:
        return None if self.indice is None else self.emocoes[self.indice]

    @property
    def confianca(self) -> float:
        return 0.0 if self.probabilidades is None else float(np.max(self.probabilidades))

    @property
    def incerto(self) -> bool:
        return self.confianca < config.LIMIAR_CONFIANCA


# ---------------------------------------------------------------------------
# Geometria do alinhamento
# ---------------------------------------------------------------------------
def matriz_alinhamento(olho_esq: np.ndarray, olho_dir: np.ndarray, lado: int = config.TAMANHO_FACE) -> np.ndarray:
    """M = T(c_dest) · S(s) · R(−θ) · T(−c_olhos)

    1. T(−c_olhos): leva o ponto médio dos olhos para a origem;
    2. R(−θ): gira para que a reta dos olhos fique horizontal,
       θ = atan2(Δy, Δx);
    3. S(s): escala para que a distância entre olhos seja DIST_OLHOS_REL·lado;
    4. T(c_dest): posiciona o ponto médio em (lado/2, ALTURA_OLHOS_REL·lado).
    """
    olho_esq = np.asarray(olho_esq, dtype=np.float64)
    olho_dir = np.asarray(olho_dir, dtype=np.float64)
    dx, dy = olho_dir - olho_esq
    theta = np.arctan2(dy, dx)
    s = config.DIST_OLHOS_REL * lado / np.hypot(dx, dy)
    centro = (olho_esq + olho_dir) / 2.0
    destino = (lado / 2.0, config.ALTURA_OLHOS_REL * lado)
    return compor(translacao(*destino), escala(s), rotacao(-theta), translacao(-centro[0], -centro[1]))


def matriz_recorte(caixa: tuple[int, int, int, int], lado: int = config.TAMANHO_FACE) -> np.ndarray:
    """Sem olhos confiáveis: apenas escala + translação da caixa da face.
    M = T(lado/2, lado/2) · S(lado/w) · T(−c_caixa)."""
    x, y, w, h = caixa
    centro = (x + w / 2.0, y + h / 2.0)
    return compor(translacao(lado / 2.0, lado / 2.0), escala(lado / w), translacao(-centro[0], -centro[1]))


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class PipelineEmocoes:
    """Encadeia detecção (Haar/OpenCV), alinhamento, HOG e classificador.

    modelo: classificador treinado (None = só detecta e alinha).
    alfa: fator da suavização exponencial aplicada à face principal.
    """

    def __init__(self, modelo: ModeloEmocoes | None = None, alfa: float = config.ALFA_SUAVIZACAO):
        caminho = cv2.data.haarcascades
        self.det_face = cv2.CascadeClassifier(caminho + "haarcascade_frontalface_default.xml")
        self.det_olhos = cv2.CascadeClassifier(caminho + "haarcascade_eye.xml")
        if self.det_face.empty() or self.det_olhos.empty():
            raise RuntimeError("classificadores Haar não encontrados — instale opencv-python 4.x")
        self.modelo = modelo
        self.suavizador = SuavizadorExponencial(alfa)

    # -- detecção ----------------------------------------------------------
    def detectar_faces(self, cinza_u8: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Caixas (x, y, w, h) das faces, da maior para a menor.

        Ignora faces menores que 1/8 do lado menor da imagem (mínimo 48 px).
        """
        menor = max(48, min(cinza_u8.shape) // 8)
        faces = self.det_face.detectMultiScale(cinza_u8, scaleFactor=1.1, minNeighbors=5, minSize=(menor, menor))
        faces = [tuple(int(v) for v in f) for f in faces]
        return sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

    def localizar_olhos(self, cinza_u8: np.ndarray, caixa) -> tuple[np.ndarray, np.ndarray] | None:
        """Procura dois olhos na metade superior da face e valida a geometria."""
        x, y, w, h = caixa
        roi = cinza_u8[y:y + h // 2 + h // 10, x:x + w]
        cand = self.det_olhos.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=6,
                                               minSize=(w // 8, w // 8), maxSize=(w // 2, w // 2))
        centros = [np.array([x + ex + ew / 2.0, y + ey + eh / 2.0]) for ex, ey, ew, eh in cand]
        esquerdos = [c for c in centros if c[0] < x + w / 2.0]
        direitos = [c for c in centros if c[0] >= x + w / 2.0]
        if not esquerdos or not direitos:
            return None
        # par mais nivelado entre um candidato de cada lado
        melhor = min(((e, d) for e in esquerdos for d in direitos), key=lambda p: abs(p[0][1] - p[1][1]))
        e, d = melhor
        delta = d - e
        dist = np.hypot(*delta)
        angulo = abs(np.degrees(np.arctan2(delta[1], delta[0])))
        if not (0.25 * w <= dist <= 0.65 * w) or angulo > 30:
            return None
        return e, d

    # -- processamento -----------------------------------------------------
    def alinhar(self, cinza: np.ndarray, cinza_u8: np.ndarray, caixa) -> ResultadoFace:
        """Recorta a face 48×48 por warp afim: alinhada pelos olhos quando eles
        são encontrados, ou só pela caixa da detecção caso contrário."""
        olhos = self.localizar_olhos(cinza_u8, caixa)
        m = matriz_alinhamento(*olhos) if olhos else matriz_recorte(caixa)
        lado = config.TAMANHO_FACE
        face = para_uint8(transformar_imagem(cinza, m, (lado, lado)))
        return ResultadoFace(caixa=caixa, olhos=olhos, matriz=m, face=face)

    def classificar(self, face_u8: np.ndarray) -> np.ndarray | None:
        """Probabilidades por emoção da face alinhada (None se não há modelo)."""
        if self.modelo is None:
            return None
        return self.modelo.proba(hog(preparar_face(face_u8)))[0]

    def processar(self, quadro_bgr: np.ndarray, max_faces: int = 3, suavizar: bool = True) -> list[ResultadoFace]:
        """Executa o pipeline completo em um quadro BGR.

        Processa até `max_faces` faces (as maiores). Só a principal passa pela
        suavização temporal; sem nenhuma face, o estado do filtro é zerado.
        """
        cinza = para_cinza(quadro_bgr)
        cinza_u8 = para_uint8(cinza)
        resultados = []
        faces = self.detectar_faces(cinza_u8)[:max_faces]
        if not faces:
            self.suavizador.reiniciar()
        for i, caixa in enumerate(faces):
            r = self.alinhar(cinza, cinza_u8, caixa)
            p = self.classificar(r.face)
            if p is not None:
                # A face principal (maior) é filtrada no tempo; as demais não.
                r.probabilidades = self.suavizador.atualizar(p) if (suavizar and i == 0) else p
                r.emocoes = self.modelo.emocoes
            resultados.append(r)
        return resultados
