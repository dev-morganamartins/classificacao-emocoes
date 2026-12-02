"""Interface assistiva (OpenCV + Pillow para texto acentuado).

Princípios de design para o público com TEA:
    * Pictograma + palavra + frase literal: a mesma informação por três canais.
    * Cores suaves e fixas por emoção; nenhuma animação piscante.
    * O rótulo só troca depois da suavização temporal (sem "pisca-pisca").
    * Quando a confiança é baixa, a interface diz "Não tenho certeza" em vez
      de arriscar um rótulo errado.
    * Modo JOGO "Imite a emoção": reforço positivo, sem som e sem punição.

Os pictogramas são desenhados por algoritmos de Computação Gráfica do próprio
projeto: o contorno do rosto pela rasterização do ponto médio e o
preenchimento por flood fill (ver recorrencia.py).
"""

from __future__ import annotations

import time
import unicodedata
from functools import lru_cache

import cv2
import numpy as np

from . import config
from .pipeline import ResultadoFace
from .recorrencia import circulo_ponto_medio, flood_fill

FUNDO = (236, 241, 245)        # BGR, bege claro
TRILHO = (214, 220, 225)       # fundo das barras
TEXTO = (45, 52, 60)
TEXTO_SUAVE = (105, 112, 120)

# Fontes com acentuação completa (a fonte embutida do Pillow não tem "á").
FONTES_SISTEMA = ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf")
LARGURA_PAINEL = 360

try:
    from PIL import Image, ImageDraw, ImageFont

    _PIL = True
except ImportError:  # pragma: no cover
    _PIL = False


@lru_cache(maxsize=16)
def _fonte(tamanho: int):
    for nome in FONTES_SISTEMA:
        try:
            return ImageFont.truetype(nome, tamanho)
        except OSError:
            continue
    return ImageFont.load_default(size=tamanho)


def escrever(img: np.ndarray, texto: str, pos: tuple[int, int], tamanho: int = 22, cor=TEXTO) -> None:
    """Escreve texto com acentos (Pillow). Sem Pillow, remove acentos e usa cv2."""
    if _PIL:
        x, y = pos
        fonte = _fonte(tamanho)
        caixa = fonte.getbbox(texto)
        larg, alt = caixa[2] + 4, caixa[3] + 6
        h, w = img.shape[:2]
        if x >= w or y >= h:
            return
        x1, y1 = min(w, x + larg), min(h, y + alt)
        recorte = Image.fromarray(img[y:y1, x:x1][..., ::-1].copy())
        ImageDraw.Draw(recorte).text((0, 0), texto, font=fonte, fill=tuple(int(c) for c in cor[::-1]))
        img[y:y1, x:x1] = np.asarray(recorte)[..., ::-1]
    else:
        sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
        cv2.putText(img, sem_acento, (pos[0], pos[1] + tamanho), cv2.FONT_HERSHEY_SIMPLEX,
                    tamanho / 32, cor, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Pictogramas
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def pictograma(emocao: str, lado: int = 160) -> np.ndarray:
    """Desenha o rosto-pictograma da emoção (imagem BGR lado×lado, em cache).

    Contorno pela circunferência do ponto médio, preenchimento por flood
    fill a partir do centro e olhos/sobrancelhas/boca variando por emoção.
    As coordenadas são dadas para lado = 160 e escaladas por k.
    """
    img = np.full((lado, lado, 3), FUNDO, np.uint8)
    c = lado // 2
    r = int(lado * 0.42)
    contorno = (70, 60, 50)
    # Contorno: algoritmo do ponto médio (pontos individuais, engrossados)
    for x, y in circulo_ponto_medio(c, c, r):
        cv2.circle(img, (x, y), 1, contorno, -1)
    # Preenchimento: flood fill a partir do centro
    pele = config.CORES_BGR.get(emocao, (200, 200, 200))
    img = flood_fill(img, (c, c), pele)

    k = lado / 160.0

    def p(x, y):
        return int(c + x * k), int(c + y * k)

    olho_r = int(7 * k)
    abertura = {"surpresa": 1.6, "medo": 1.5}.get(emocao, 1.0)
    for lado_x in (-25, 25):
        cv2.ellipse(img, p(lado_x, -12), (olho_r, int(olho_r * abertura)), 0, 0, 360, contorno, -1, cv2.LINE_AA)

    espessura = max(2, int(4 * k))
    # Sobrancelhas: (inclinação interna, altura)
    sobr = {"raiva": (10, -32), "tristeza": (-9, -32), "medo": (-8, -40), "surpresa": (0, -42),
            "nojo": (6, -32)}.get(emocao, (0, -34))
    for sinal in (-1, 1):
        ext = p(sinal * 40, sobr[1] - (sobr[0] if sobr[0] < 0 else 0))
        inte = p(sinal * 12, sobr[1] + sobr[0])
        cv2.line(img, ext, inte, contorno, espessura, cv2.LINE_AA)

    # Boca
    if emocao == "alegria":
        cv2.ellipse(img, p(0, 18), (int(30 * k), int(20 * k)), 0, 10, 170, contorno, espessura, cv2.LINE_AA)
    elif emocao == "tristeza":
        cv2.ellipse(img, p(0, 42), (int(26 * k), int(14 * k)), 0, 200, 340, contorno, espessura, cv2.LINE_AA)
    elif emocao == "surpresa":
        cv2.ellipse(img, p(0, 32), (int(12 * k), int(16 * k)), 0, 0, 360, contorno, -1, cv2.LINE_AA)
    elif emocao == "medo":
        cv2.ellipse(img, p(0, 34), (int(20 * k), int(9 * k)), 0, 0, 360, contorno, espessura, cv2.LINE_AA)
    elif emocao == "raiva":
        cv2.line(img, p(-22, 36), p(22, 36), contorno, espessura, cv2.LINE_AA)
    elif emocao == "nojo":
        pts = np.array([p(-24, 36), p(-8, 30), p(8, 36), p(24, 28)], np.int32)
        cv2.polylines(img, [pts], False, contorno, espessura, cv2.LINE_AA)
    else:  # neutro
        cv2.line(img, p(-20, 32), p(20, 32), contorno, espessura, cv2.LINE_AA)
    return img


def pictograma_incerto(lado: int = 160) -> np.ndarray:
    img = np.full((lado, lado, 3), FUNDO, np.uint8)
    for x, y in circulo_ponto_medio(lado // 2, lado // 2, int(lado * 0.42)):
        cv2.circle(img, (x, y), 1, (150, 140, 130), -1)
    escrever(img, "?", (lado // 2 - 14, lado // 2 - 34), 56, TEXTO_SUAVE)
    return img


# ---------------------------------------------------------------------------
# Desenho sobre o vídeo e painel lateral
# ---------------------------------------------------------------------------
def desenhar_faces(quadro: np.ndarray, resultados: list[ResultadoFace]) -> None:
    """Desenha no quadro a caixa de cada face (mais grossa na principal), os
    olhos detectados e o rótulo da emoção, se a confiança for suficiente."""
    for i, r in enumerate(resultados):
        x, y, w, h = r.caixa
        cor = config.CORES_BGR.get(r.emocao, (200, 200, 200)) if r.emocao and not r.incerto else (200, 200, 200)
        cv2.rectangle(quadro, (x, y), (x + w, y + h), cor, 3 if i == 0 else 1, cv2.LINE_AA)
        if r.olhos:
            for o in r.olhos:
                cv2.circle(quadro, tuple(np.rint(o).astype(int)), 4, (90, 200, 90), -1, cv2.LINE_AA)
        if r.emocao and not r.incerto:
            escrever(quadro, config.ROTULOS[r.emocao], (x, max(0, y - 30)), 24, cor)


def barras(painel: np.ndarray, r: ResultadoFace, topo: int) -> None:
    for j, e in enumerate(r.emocoes):
        y = topo + j * 30
        valor = float(r.probabilidades[j])
        escrever(painel, config.ROTULOS[e], (16, y), 17, TEXTO)
        x0, x1 = 120, LARGURA_PAINEL - 60
        cv2.rectangle(painel, (x0, y + 4), (x1, y + 20), TRILHO, -1)
        cv2.rectangle(painel, (x0, y + 4), (x0 + int((x1 - x0) * valor), y + 20), config.CORES_BGR[e], -1)
        escrever(painel, f"{valor * 100:3.0f}%", (x1 + 6, y + 1), 15, TEXTO_SUAVE)


def painel_reconhecer(altura: int, resultados: list[ResultadoFace], tem_modelo: bool) -> np.ndarray:
    """Painel lateral do modo reconhecer: pictograma, palavra, frase literal e
    barras de probabilidade da face principal (ou "Não tenho certeza")."""
    painel = np.full((altura, LARGURA_PAINEL, 3), FUNDO, np.uint8)
    escrever(painel, "Como a pessoa se sente?", (16, 14), 24)
    if not tem_modelo:
        escrever(painel, "Nenhum modelo carregado.", (16, 70), 18, TEXTO_SUAVE)
        escrever(painel, "Rode: python main.py calibrar", (16, 96), 16, TEXTO_SUAVE)
        return painel
    if not resultados:
        escrever(painel, "Procurando um rosto...", (16, 70), 20, TEXTO_SUAVE)
        return painel
    r = resultados[0]
    if r.incerto:
        img, titulo, frase = pictograma_incerto(), "Não tenho certeza", "Olhe de novo para o rosto da pessoa."
    else:
        img, titulo, frase = pictograma(r.emocao), config.ROTULOS[r.emocao], config.FRASES[r.emocao]
    lado = img.shape[0]
    x = (LARGURA_PAINEL - lado) // 2
    painel[56:56 + lado, x:x + lado] = img
    escrever(painel, titulo, (16, 56 + lado + 8), 34)
    escrever(painel, frase, (16, 56 + lado + 52), 15, TEXTO_SUAVE)
    barras(painel, r, 56 + lado + 86)
    return painel


class JogoImitar:
    """Mostra uma emoção-alvo; a pessoa imita. Acerto = probabilidade da
    emoção-alvo ≥ 0,5 mantida por TEMPO_ALVO segundos."""

    TEMPO_ALVO = 1.5

    def __init__(self, emocoes: list[str]):
        self.emocoes = [e for e in emocoes if e != "nojo"] or list(emocoes)
        self.rng = np.random.default_rng()
        self.acertos = 0
        self.alvo = self.rng.choice(self.emocoes)
        self.inicio_acerto: float | None = None
        self.comemorando_ate = 0.0

    def proxima(self) -> None:
        opcoes = [e for e in self.emocoes if e != self.alvo] or self.emocoes
        self.alvo = self.rng.choice(opcoes)
        self.inicio_acerto = None

    def atualizar(self, r: ResultadoFace | None) -> float:
        """Retorna o progresso [0, 1] do acerto atual."""
        agora = time.time()
        if agora < self.comemorando_ate:
            return 1.0
        if r is None or r.probabilidades is None:
            self.inicio_acerto = None
            return 0.0
        p = float(r.probabilidades[r.emocoes.index(self.alvo)])
        if p >= 0.5:
            self.inicio_acerto = self.inicio_acerto or agora
            progresso = (agora - self.inicio_acerto) / self.TEMPO_ALVO
            if progresso >= 1.0:
                self.acertos += 1
                self.comemorando_ate = agora + 2.0
                self.proxima()
                return 1.0
            return progresso
        self.inicio_acerto = None
        return 0.0

    def painel(self, altura: int, progresso: float) -> np.ndarray:
        """Painel lateral do jogo: emoção-alvo e barra de progresso, ou a
        tela de comemoração por 2 s depois de um acerto."""
        painel = np.full((altura, LARGURA_PAINEL, 3), FUNDO, np.uint8)
        if time.time() < self.comemorando_ate:
            escrever(painel, "Muito bem!", (16, 20), 40, (80, 150, 80))
            escrever(painel, f"Acertos: {self.acertos}", (16, 80), 24)
            estrela = np.array([[180 + 70 * np.cos(a - np.pi / 2) * (1 if i % 2 == 0 else 0.45),
                                 230 + 70 * np.sin(a - np.pi / 2) * (1 if i % 2 == 0 else 0.45)]
                                for i, a in enumerate(np.linspace(0, 2 * np.pi, 11)[:-1])], np.int32)
            cv2.fillPoly(painel, [estrela], (90, 200, 235), cv2.LINE_AA)
            return painel
        escrever(painel, "Faça esta cara:", (16, 14), 24)
        img = pictograma(self.alvo)
        lado = img.shape[0]
        x = (LARGURA_PAINEL - lado) // 2
        painel[56:56 + lado, x:x + lado] = img
        escrever(painel, config.ROTULOS[self.alvo], (16, 56 + lado + 8), 34)
        y = 56 + lado + 60
        cv2.rectangle(painel, (16, y), (LARGURA_PAINEL - 16, y + 22), TRILHO, -1)
        cv2.rectangle(painel, (16, y), (16 + int((LARGURA_PAINEL - 32) * min(progresso, 1.0)), y + 22),
                      config.CORES_BGR[self.alvo], -1)
        escrever(painel, f"Acertos: {self.acertos}", (16, y + 36), 20)
        escrever(painel, "[P] trocar emoção", (16, y + 66), 15, TEXTO_SUAVE)
        return painel


def painel_detalhes(r: ResultadoFace) -> np.ndarray:
    """Sobreposição didática com os cálculos do quadro atual (tecla D)."""
    from .caracteristicas import preparar_face, visualizar_hog

    face_grande = cv2.resize(r.face, (144, 144), interpolation=cv2.INTER_NEAREST)
    prep = cv2.resize((preparar_face(r.face) * 255).astype(np.uint8), (144, 144), interpolation=cv2.INTER_NEAREST)
    hog_img = cv2.resize(visualizar_hog(preparar_face(r.face), 3), (144, 144))
    faixa = np.hstack([face_grande, prep, hog_img])
    faixa = cv2.cvtColor(faixa, cv2.COLOR_GRAY2BGR)
    caixa = np.full((faixa.shape[0] + 120, faixa.shape[1], 3), (40, 40, 40), np.uint8)
    caixa[:faixa.shape[0]] = faixa
    escrever(caixa, "alinhada (warp)   equaliz.+gauss   HOG", (6, 148), 13, (230, 230, 230))
    linhas = ["M = T·S·R·T⁻¹ (" + ("olhos" if r.olhos else "caixa") + "):"]
    for linha in r.matriz:
        linhas.append("  [" + "  ".join(f"{v:8.3f}" for v in linha) + " ]")
    for i, t in enumerate(linhas):
        escrever(caixa, t, (6, 168 + i * 18), 13, (230, 230, 230))
    return caixa
