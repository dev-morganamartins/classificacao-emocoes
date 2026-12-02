"""Classificador: PCA (autovetores da covariância) + regressão softmax.

Toda a parte de aprendizado é escrita com NumPy para expor a Álgebra Linear:

PCA
    Dados X ∈ R^{n×d} (n faces, d = 1764 características HOG):
        μ = média das linhas;  Xc = X − 1μᵀ
        C = Xcᵀ Xc / (n − 1)                 (matriz de covariância d×d)
        C v_i = λ_i v_i                      (autovalores/autovetores, eigh)
    Mantêm-se os k autovetores de maior λ que explicam ≥ 95% da variância.
    Projeção com branqueamento: Z = Xc V_k Λ_k^{−1/2}.

Regressão softmax (logística multinomial)
        scores  S = Z W + 1bᵀ                (W ∈ R^{k×K}, K classes)
        P_ij = exp(S_ij) / Σ_c exp(S_ic)
        perda  L = −(1/n) Σ_i ω_{y_i} log P_{i,y_i} + (λ/2)‖W‖²
        ∇_W L = Zᵀ (Ω (P − Y)) / n + λW      (Y = one-hot, Ω = pesos por classe)
    Otimização por gradiente descendente em mini-lotes com Adam.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------
@dataclass
class PCA:
    """Análise de Componentes Principais pela decomposição espectral da covariância.

    Guarda a média μ e os k autovetores de maior autovalor (colunas de
    `componentes`). Com `branquear`, cada componente é dividido por √λ, de
    modo que todas as coordenadas projetadas têm variância 1.
    """

    variancia: float = 0.95
    max_componentes: int = 200
    branquear: bool = True
    media: np.ndarray | None = None
    componentes: np.ndarray | None = None     # d × k (colunas ortonormais)
    autovalores: np.ndarray | None = None     # k
    razao_variancia: np.ndarray | None = None

    def ajustar(self, x: np.ndarray) -> "PCA":
        """Calcula μ, C = XcᵀXc/(n−1) e seus autovetores; escolhe o menor k
        cuja variância acumulada atinge `variancia` (limitado a max_componentes)."""
        x = np.asarray(x, dtype=np.float64)
        n = x.shape[0]
        self.media = x.mean(axis=0)
        xc = x - self.media
        cov = xc.T @ xc / max(n - 1, 1)
        lam, v = np.linalg.eigh(cov)              # C simétrica → autovetores ortonormais
        ordem = np.argsort(lam)[::-1]
        lam, v = np.clip(lam[ordem], 0.0, None), v[:, ordem]
        razao = lam / lam.sum()
        k = int(np.searchsorted(np.cumsum(razao), self.variancia) + 1)
        k = max(1, min(k, self.max_componentes, n - 1 if n > 1 else 1))
        self.componentes = v[:, :k]
        self.autovalores = lam[:k]
        self.razao_variancia = razao[:k]
        return self

    def transformar(self, x: np.ndarray) -> np.ndarray:
        """Projeta: Z = (X − μ) V_k, dividido por √λ se houver branqueamento."""
        z = (np.asarray(x, dtype=np.float64) - self.media) @ self.componentes
        if self.branquear:
            z = z / np.sqrt(self.autovalores + 1e-8)
        return z

    def reconstruir(self, z: np.ndarray) -> np.ndarray:
        """Operação inversa aproximada: X̂ = Z V_kᵀ + μ (perde os componentes descartados)."""
        if self.branquear:
            z = z * np.sqrt(self.autovalores + 1e-8)
        return z @ self.componentes.T + self.media


# ---------------------------------------------------------------------------
# Regressão softmax
# ---------------------------------------------------------------------------
def softmax(s: np.ndarray) -> np.ndarray:
    """Softmax numericamente estável: subtrair o máximo da linha não altera
    o resultado, pois exp(s − m)/Σexp(s − m) = exp(s)/Σexp(s)."""
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass
class RegressaoSoftmax:
    """Regressão logística multinomial (softmax) com regularização L2.

    Parâmetros aprendidos: W (k×K) e b (K). `historico` guarda a perda ao
    fim de cada época.
    """

    n_classes: int
    taxa: float = 0.01
    epocas: int = 60
    lote: int = 256
    lambda_l2: float = 1e-3
    semente: int = 0
    w: np.ndarray | None = None
    b: np.ndarray | None = None
    historico: list = field(default_factory=list)

    def ajustar(self, z: np.ndarray, y: np.ndarray, pesos_classe: np.ndarray | None = None,
                verbose: bool = False) -> "RegressaoSoftmax":
        """Treina por gradiente descendente em mini-lotes com o otimizador Adam.

        Em cada lote: P = softmax(ZW + b), erro = ω·(P − Y)/m e
        ∇W = Zᵀ·erro + λW. O Adam mantém médias móveis do gradiente (m) e do
        seu quadrado (v), corrige o viés inicial e dá o passo
        W ← W − taxa · m̂ / (√v̂ + ε). `pesos_classe` = ω por classe.
        """
        rng = np.random.default_rng(self.semente)
        n, d = z.shape
        k = self.n_classes
        self.w = rng.normal(0.0, 0.01, (d, k))
        self.b = np.zeros(k)
        omega = np.ones(k) if pesos_classe is None else np.asarray(pesos_classe, dtype=np.float64)
        y_onehot = np.eye(k)[y]

        # Estado do Adam (médias móveis exponenciais do gradiente e do seu quadrado)
        mw, vw = np.zeros_like(self.w), np.zeros_like(self.w)
        mb, vb = np.zeros_like(self.b), np.zeros_like(self.b)
        b1, b2, eps = 0.9, 0.999, 1e-8
        passo = 0
        for epoca in range(self.epocas):
            ordem = rng.permutation(n)
            for ini in range(0, n, self.lote):
                idx = ordem[ini:ini + self.lote]
                zb, yb = z[idx], y_onehot[idx]
                wb = omega[y[idx]][:, None]
                p = softmax(zb @ self.w + self.b)
                erro = wb * (p - yb) / len(idx)
                gw = zb.T @ erro + self.lambda_l2 * self.w
                gb = erro.sum(axis=0)
                passo += 1
                mw = b1 * mw + (1 - b1) * gw
                vw = b2 * vw + (1 - b2) * gw ** 2
                mb = b1 * mb + (1 - b1) * gb
                vb = b2 * vb + (1 - b2) * gb ** 2
                corr1, corr2 = 1 - b1 ** passo, 1 - b2 ** passo
                self.w -= self.taxa * (mw / corr1) / (np.sqrt(vw / corr2) + eps)
                self.b -= self.taxa * (mb / corr1) / (np.sqrt(vb / corr2) + eps)
            perda = self.perda(z, y, omega)
            self.historico.append(perda)
            if verbose and (epoca % 10 == 0 or epoca == self.epocas - 1):
                acc = (self.prever(z) == y).mean()
                print(f"  época {epoca + 1:3d}/{self.epocas}  perda={perda:.4f}  acurácia(treino)={acc:.3f}")
        return self

    def proba(self, z: np.ndarray) -> np.ndarray:
        return softmax(np.atleast_2d(z) @ self.w + self.b)

    def prever(self, z: np.ndarray) -> np.ndarray:
        return self.proba(z).argmax(axis=1)

    def perda(self, z: np.ndarray, y: np.ndarray, omega: np.ndarray | None = None) -> float:
        """Entropia cruzada ponderada por classe + termo L2 (λ/2)‖W‖²."""
        p = self.proba(z)
        omega = np.ones(self.n_classes) if omega is None else omega
        nll = -(omega[y] * np.log(p[np.arange(len(y)), y] + 1e-12)).mean()
        return float(nll + 0.5 * self.lambda_l2 * (self.w ** 2).sum())


def pesos_balanceados(y: np.ndarray, n_classes: int) -> np.ndarray:
    """ω_c = n / (K · n_c): classes raras (ex.: nojo no FER-2013) pesam mais."""
    contagem = np.bincount(y, minlength=n_classes).astype(np.float64)
    pesos = np.zeros(n_classes)
    presentes = contagem > 0
    pesos[presentes] = len(y) / (presentes.sum() * contagem[presentes])
    return pesos


# ---------------------------------------------------------------------------
# Modelo completo (PCA + softmax) com persistência em .npz
# ---------------------------------------------------------------------------
@dataclass
class ModeloEmocoes:
    """Modelo completo: vetor HOG → PCA → regressão softmax → probabilidades por emoção."""

    emocoes: list[str]
    pca: PCA
    clf: RegressaoSoftmax

    @classmethod
    def treinar(cls, x: np.ndarray, y: np.ndarray, emocoes: list[str], epocas: int = 60,
                taxa: float = 0.01, lambda_l2: float = 1e-3, verbose: bool = True) -> "ModeloEmocoes":
        """Ajusta o PCA em X, projeta e treina a softmax com pesos balanceados por classe.

        x: matriz n×1764 de características; y: índices das classes em `emocoes`.
        """
        pca = PCA().ajustar(x)
        if verbose:
            print(f"PCA: {x.shape[1]} → {pca.componentes.shape[1]} componentes "
                  f"({pca.razao_variancia.sum() * 100:.1f}% da variância)")
        z = pca.transformar(x)
        clf = RegressaoSoftmax(len(emocoes), taxa=taxa, epocas=epocas, lambda_l2=lambda_l2)
        clf.ajustar(z, y, pesos_balanceados(y, len(emocoes)), verbose=verbose)
        return cls(list(emocoes), pca, clf)

    def proba(self, x: np.ndarray) -> np.ndarray:
        return self.clf.proba(self.pca.transformar(np.atleast_2d(x)))

    def prever(self, x: np.ndarray) -> np.ndarray:
        return self.proba(x).argmax(axis=1)

    def salvar(self, caminho: str | Path) -> None:
        """Grava média, componentes, autovalores do PCA e W, b da softmax num .npz."""
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            caminho,
            emocoes=np.array(self.emocoes),
            media=self.pca.media, componentes=self.pca.componentes,
            autovalores=self.pca.autovalores, razao=self.pca.razao_variancia,
            branquear=np.array(self.pca.branquear),
            w=self.clf.w, b=self.clf.b,
        )

    @classmethod
    def carregar(cls, caminho: str | Path) -> "ModeloEmocoes":
        """Reconstrói o modelo a partir do .npz gravado por `salvar` (sem pickle)."""
        d = np.load(caminho, allow_pickle=False)
        pca = PCA(branquear=bool(d["branquear"]), media=d["media"], componentes=d["componentes"],
                  autovalores=d["autovalores"], razao_variancia=d["razao"])
        emocoes = [str(e) for e in d["emocoes"]]
        clf = RegressaoSoftmax(len(emocoes), w=d["w"], b=d["b"])
        return cls(emocoes, pca, clf)


def matriz_confusao(y_real: np.ndarray, y_prev: np.ndarray, n_classes: int) -> np.ndarray:
    """M[i, j] = nº de amostras da classe real i previstas como j (diagonal = acertos)."""
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(m, (y_real, y_prev), 1)
    return m
