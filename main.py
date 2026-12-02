"""Classificação de Emoções Faciais via IA — Tecnologia Assistiva para o TEA.

Uso (veja README.md):
    python main.py                               # abre o site Espelho de Emoções (comece por aqui)
    python main.py calibrar                      # grava suas expressões e treina um modelo pessoal
    python main.py camera                        # reconhecimento em tempo real + jogo "Imite a emoção"
    python main.py treinar --dados fer2013/train # treina com a base FER-2013
    python main.py avaliar --dados fer2013/test  # acurácia e matriz de confusão
    python main.py imagem foto.jpg               # classifica uma foto
    python main.py demo foto.jpg                 # salva cada etapa matemática do pipeline
    python main.py explicar foto.jpg             # mostra com números como a IA decide
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

if __name__ == "__main__" and len(sys.argv) == 1:
    # Sem comando: abre o site. Ele não precisa do NumPy nem do OpenCV, então roda antes desses imports.
    from abrir_site import abrir

    abrir()
    sys.exit()

import cv2
import numpy as np

from emocoes import config
from emocoes.algebra import gradientes, magnitude_orientacao, para_cinza, para_uint8
from emocoes.caracteristicas import preparar_face, visualizar_hog
from emocoes.dataset import carregar, montar_matriz
from emocoes.interface import (FUNDO, LARGURA_PAINEL, JogoImitar, desenhar_faces, escrever, painel_detalhes,
                               painel_reconhecer, pictograma)
from emocoes.modelo import ModeloEmocoes, matriz_confusao
from emocoes.pipeline import PipelineEmocoes
from emocoes.recorrencia import escalas_deteccao, imagem_integral

ALTURA_TELA = 600
JANELA = "Emocoes TEA"


# ---------------------------------------------------------------------------
# utilidades
# ---------------------------------------------------------------------------
def carregar_modelo(caminho: str | None, obrigatorio: bool = False) -> ModeloEmocoes | None:
    """Carrega o .npz do modelo (padrão: config.MODELO_PADRAO).

    Se não existir, encerra o programa quando `obrigatorio`; senão avisa e retorna None.
    """
    caminho = Path(caminho) if caminho else config.MODELO_PADRAO
    if caminho.exists():
        modelo = ModeloEmocoes.carregar(caminho)
        print(f"Modelo carregado: {caminho}  (classes: {', '.join(modelo.emocoes)})")
        return modelo
    msg = f"Modelo não encontrado em {caminho}. Rode 'python main.py calibrar' ou 'python main.py treinar'."
    if obrigatorio:
        sys.exit(msg)
    print(msg)
    return None


def abrir_camera(indice: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(indice)
    if not cap.isOpened():
        cap = cv2.VideoCapture(indice)
    if not cap.isOpened():
        sys.exit(f"Não foi possível abrir a câmera {indice}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def redimensionar(quadro: np.ndarray, altura: int = ALTURA_TELA) -> np.ndarray:
    h, w = quadro.shape[:2]
    return cv2.resize(quadro, (int(w * altura / h), altura))


def imprimir_confusao(m: np.ndarray, emocoes: list[str]) -> None:
    print("\nMatriz de confusão (linhas = real, colunas = previsto):")
    print(" " * 10 + "".join(f"{e[:7]:>8}" for e in emocoes))
    for i, e in enumerate(emocoes):
        print(f"{e:>10}" + "".join(f"{v:8d}" for v in m[i]))
    with np.errstate(invalid="ignore", divide="ignore"):
        rev = np.diag(m) / m.sum(axis=1)
    print("\nRevocação por classe: " + ", ".join(f"{e}={r:.2f}" for e, r in zip(emocoes, rev) if not np.isnan(r)))


# ---------------------------------------------------------------------------
# comandos
# ---------------------------------------------------------------------------
def cmd_treinar(args) -> None:
    """Treina o classificador com uma ou mais bases e salva o modelo.

    Separa uma fração aleatória para validação (semente fixa), extrai HOG
    com espelhamento só no treino e imprime acurácia e matriz de confusão.
    """
    imagens, rotulos = [], []
    uso = {args.csv_uso} if args.csv_uso else None
    for base in args.dados:
        im, ro = carregar(base, uso, args.limite_por_classe)
        print(f"{base}: {len(im)} imagens")
        imagens += im
        rotulos += ro
    if not imagens:
        sys.exit("Nenhuma imagem encontrada.")
    emocoes = [e for e in config.EMOCOES if e in set(rotulos)]
    print("Classes:", ", ".join(f"{e}={rotulos.count(e)}" for e in emocoes))

    rng = np.random.default_rng(42)
    ordem = rng.permutation(len(imagens))
    n_val = int(len(imagens) * args.validacao)
    val, tre = ordem[:n_val], ordem[n_val:]

    print("Extraindo características HOG (com espelhamento)...")
    t0 = time.time()
    x, y = montar_matriz([imagens[i] for i in tre], [rotulos[i] for i in tre], emocoes, aumentar=True)
    print(f"  X = {x.shape}  ({time.time() - t0:.1f}s)")
    modelo = ModeloEmocoes.treinar(x, y, emocoes, epocas=args.epocas, taxa=args.taxa)
    print(f"Acurácia no treino: {(modelo.prever(x) == y).mean():.3f}")

    if n_val:
        xv, yv = montar_matriz([imagens[i] for i in val], [rotulos[i] for i in val], emocoes, aumentar=False,
                               verbose=False)
        pv = modelo.prever(xv)
        print(f"Acurácia na validação ({n_val} imagens): {(pv == yv).mean():.3f}")
        imprimir_confusao(matriz_confusao(yv, pv, len(emocoes)), emocoes)

    modelo.salvar(args.saida)
    print(f"\nModelo salvo em {args.saida}")


def cmd_avaliar(args) -> None:
    """Avalia um modelo salvo numa base de teste (acurácia e matriz de confusão)."""
    modelo = carregar_modelo(args.modelo, obrigatorio=True)
    im, ro = carregar(args.dados, {args.csv_uso} if args.csv_uso else None)
    x, y = montar_matriz(im, ro, modelo.emocoes, aumentar=False)
    p = modelo.prever(x)
    print(f"Acurácia: {(p == y).mean():.3f}  ({len(y)} imagens)")
    imprimir_confusao(matriz_confusao(y, p, len(modelo.emocoes)), modelo.emocoes)


def cmd_calibrar(args) -> None:
    """Grava faces alinhadas de cada emoção e treina um modelo pessoal."""
    emocoes = args.emocoes.split(",") if args.emocoes else ["alegria", "tristeza", "surpresa", "raiva", "medo", "neutro"]
    for e in emocoes:
        if e not in config.EMOCOES:
            sys.exit(f"Emoção desconhecida: {e}. Use: {', '.join(config.EMOCOES)}")
    pasta = Path(args.pasta)
    pipe = PipelineEmocoes()
    cap = abrir_camera(args.camera)
    cv2.namedWindow(JANELA)

    try:
        for emocao in emocoes:
            destino = pasta / emocao
            destino.mkdir(parents=True, exist_ok=True)
            inicial = len(list(destino.glob("*.png")))
            gravadas, gravando, quadro_n = 0, False, 0
            while gravadas < args.amostras:
                ok, quadro = cap.read()
                if not ok:
                    continue
                quadro = cv2.flip(quadro, 1)
                resultados = pipe.processar(quadro, max_faces=1, suavizar=False)
                quadro_n += 1
                if gravando and resultados and quadro_n % 2 == 0:
                    cv2.imwrite(str(destino / f"{inicial + gravadas:04d}.png"), resultados[0].face)
                    gravadas += 1
                tela = redimensionar(quadro)
                fator = ALTURA_TELA / quadro.shape[0]
                for r in resultados:
                    x, y, w, h = (int(v * fator) for v in r.caixa)
                    cv2.rectangle(tela, (x, y), (x + w, y + h), (120, 200, 120) if gravando else (200, 200, 200), 2)
                painel = np.full((ALTURA_TELA, LARGURA_PAINEL, 3), FUNDO, np.uint8)
                escrever(painel, "Calibração", (16, 14), 26)
                painel[60:220, 100:260] = pictograma(emocao)
                escrever(painel, f"Faça: {config.ROTULOS[emocao]}", (16, 232), 30)
                if gravando:
                    escrever(painel, f"Gravando {gravadas}/{args.amostras}", (16, 280), 20)
                    escrever(painel, "Varie um pouco a posição da cabeça.", (16, 310), 15)
                else:
                    escrever(painel, "Aperte ESPAÇO para gravar", (16, 280), 20)
                    escrever(painel, "Q para sair", (16, 310), 15)
                    if not resultados:
                        escrever(painel, "Nenhum rosto detectado", (16, 340), 16, (80, 80, 200))
                cv2.imshow(JANELA, np.hstack([tela, painel]))
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    print("Calibração interrompida.")
                    return
                if tecla == ord(" "):
                    gravando = True
            print(f"{emocao}: {gravadas} amostras gravadas em {destino}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nTreinando modelo pessoal...")
    args.dados = [str(pasta)] + (args.extra or [])
    args.csv_uso, args.limite_por_classe, args.validacao = None, None, 0.15
    cmd_treinar(args)


def laco_camera(pipe: PipelineEmocoes, cap: cv2.VideoCapture) -> None:
    """Laço de vídeo em tempo real: processa cada quadro, desenha as faces e o
    painel (reconhecer ou jogo) e trata as teclas M, D, P e Q."""
    modo = "reconhecer"
    detalhes = False
    jogo = JogoImitar(pipe.modelo.emocoes) if pipe.modelo else None
    print("Teclas: M = alternar modo (reconhecer/jogo) | D = detalhes matemáticos | P = próxima emoção | Q = sair")
    t_ant, fps = time.time(), 0.0
    while True:
        ok, quadro = cap.read()
        if not ok:
            continue
        quadro = cv2.flip(quadro, 1)
        resultados = pipe.processar(quadro)
        tela = redimensionar(quadro)
        fator = ALTURA_TELA / quadro.shape[0]
        escalados = [replace(r, caixa=tuple(int(v * fator) for v in r.caixa),
                             olhos=tuple(o * fator for o in r.olhos) if r.olhos else None)
                     for r in resultados]
        desenhar_faces(tela, escalados)

        if modo == "jogo" and jogo:
            painel = jogo.painel(ALTURA_TELA, jogo.atualizar(resultados[0] if resultados else None))
        else:
            painel = painel_reconhecer(ALTURA_TELA, resultados, pipe.modelo is not None)

        if detalhes and resultados:
            caixa = painel_detalhes(resultados[0])
            ch, cw = caixa.shape[:2]
            if ch < tela.shape[0] and cw < tela.shape[1]:
                tela[-ch:, :cw] = caixa

        agora = time.time()
        fps = 0.9 * fps + 0.1 / max(agora - t_ant, 1e-6)
        t_ant = agora
        escrever(tela, f"{fps:4.1f} FPS   modo: {modo}", (8, 6), 15, (240, 240, 240))
        cv2.imshow(JANELA, np.hstack([tela, painel]))
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if tecla == ord("m") and jogo:
            modo = "jogo" if modo == "reconhecer" else "reconhecer"
        if tecla == ord("d"):
            detalhes = not detalhes
        if tecla == ord("p") and jogo:
            jogo.proxima()
        if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
            break


def cmd_camera(args) -> None:
    pipe = PipelineEmocoes(carregar_modelo(args.modelo))
    cap = abrir_camera(args.camera)
    cv2.namedWindow(JANELA)
    try:
        laco_camera(pipe, cap)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def cmd_imagem(args) -> None:
    """Classifica as faces de uma foto, imprime as 3 emoções mais prováveis de
    cada uma e salva a imagem anotada com o painel lateral."""
    quadro = cv2.imread(args.arquivo)
    if quadro is None:
        sys.exit(f"Não foi possível ler {args.arquivo}")
    pipe = PipelineEmocoes(carregar_modelo(args.modelo))
    resultados = pipe.processar(quadro, max_faces=10, suavizar=False)
    print(f"{len(resultados)} rosto(s) encontrado(s)")
    for i, r in enumerate(resultados):
        olhos = "olhos" if r.olhos else "caixa"
        if r.probabilidades is not None:
            top = np.argsort(r.probabilidades)[::-1][:3]
            desc = ", ".join(f"{r.emocoes[j]} {r.probabilidades[j] * 100:.0f}%" for j in top)
            print(f"  rosto {i + 1} {r.caixa} alinhado por {olhos}: {desc}")
        else:
            print(f"  rosto {i + 1} {r.caixa} alinhado por {olhos} (sem modelo)")
    saida = quadro.copy()
    desenhar_faces(saida, resultados)
    painel = painel_reconhecer(saida.shape[0], resultados, pipe.modelo is not None)
    if saida.shape[0] < 600:
        fator = 600 / saida.shape[0]
        saida = cv2.resize(saida, (int(saida.shape[1] * fator), 600))
        painel = painel_reconhecer(600, resultados, pipe.modelo is not None)
    destino = args.saida or str(Path(args.arquivo).with_name(Path(args.arquivo).stem + "_emocao.png"))
    cv2.imwrite(destino, np.hstack([saida, painel]))
    print(f"Resultado salvo em {destino}")


def cmd_demo(args) -> None:
    """Salva cada etapa do pipeline em imagens + um relatório com os números."""
    quadro = cv2.imread(args.arquivo)
    if quadro is None:
        sys.exit(f"Não foi possível ler {args.arquivo}")
    pasta = Path(args.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    modelo = carregar_modelo(args.modelo) if args.modelo or config.MODELO_PADRAO.exists() else None
    pipe = PipelineEmocoes(modelo)
    log = []

    def salvar(nome, img):
        cv2.imwrite(str(pasta / nome), img)
        log.append(f"[imagem] {nome}")

    cinza = para_cinza(quadro)
    salvar("01_original.png", quadro)
    salvar("02_cinza.png", para_uint8(cinza))
    gx, gy = gradientes(cinza)
    mag, _ = magnitude_orientacao(gx, gy)
    salvar("03_sobel_x.png", para_uint8(np.abs(gx) / max(np.abs(gx).max(), 1e-9) * 255))
    salvar("04_sobel_y.png", para_uint8(np.abs(gy) / max(np.abs(gy).max(), 1e-9) * 255))
    salvar("05_magnitude_gradiente.png", para_uint8(mag / max(mag.max(), 1e-9) * 255))
    s = imagem_integral(cinza)
    salvar("06_imagem_integral.png", para_uint8(s[1:, 1:] / s[-1, -1] * 255))
    h, w = cinza.shape
    esc = escalas_deteccao(w, h)
    log.append(f"Viola-Jones: {len(esc)} escalas, s_k = 1.1^k, de {esc[0]:.2f} a {esc[-1]:.2f}")

    resultados = pipe.processar(quadro, max_faces=10, suavizar=False)
    deteccao = quadro.copy()
    desenhar_faces(deteccao, resultados)
    salvar("07_deteccao.png", deteccao)
    log.append(f"Faces detectadas: {len(resultados)}")
    for i, r in enumerate(resultados):
        pre = f"face{i + 1}"
        log.append(f"\n{pre}: caixa={r.caixa}  alinhamento por {'olhos' if r.olhos else 'caixa'}")
        if r.olhos:
            log.append(f"  olho esquerdo={np.round(r.olhos[0], 1)}  olho direito={np.round(r.olhos[1], 1)}")
            ang = np.degrees(np.arctan2(*(r.olhos[1] - r.olhos[0])[::-1]))
            log.append(f"  inclinação θ = {ang:.2f}°")
        log.append("  M (imagem → face 48×48) =\n" + "\n".join("    " + "  ".join(f"{v:9.4f}" for v in linha)
                                                         for linha in r.matriz))
        salvar(f"08_{pre}_alinhada.png", cv2.resize(r.face, (192, 192), interpolation=cv2.INTER_NEAREST))
        prep = preparar_face(r.face)
        salvar(f"09_{pre}_preparada.png", cv2.resize(para_uint8(prep * 255), (192, 192),
                                                      interpolation=cv2.INTER_NEAREST))
        salvar(f"10_{pre}_hog.png", visualizar_hog(prep))
        if r.probabilidades is not None:
            log.append("  probabilidades: " + ", ".join(f"{e}={p:.3f}" for e, p in zip(r.emocoes, r.probabilidades)))
    (pasta / "relatorio.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))
    print(f"\nEtapas salvas em {pasta}")


def cmd_explicar(args) -> None:
    """Mostra, com números, como cada IA do sistema processa uma foto.

    1) Detector Viola-Jones: reexecutado em NumPy a partir do modelo do OpenCV.
    2) Classificador de emoções: HOG → PCA → escores → softmax.
    """
    from emocoes.caracteristicas import hog
    from emocoes.modelo import softmax
    from emocoes.viola_jones import CascataHaar, desenhar_caracteristicas, detectar, explicar_janela

    quadro = cv2.imread(args.arquivo)
    if quadro is None:
        sys.exit(f"Não foi possível ler {args.arquivo}")
    pasta = Path(args.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    cinza = para_uint8(para_cinza(quadro))
    log = []

    # ---- 1. Detector de faces ------------------------------------------------
    cascata = CascataHaar.carregar()
    t0 = time.time()
    menor = max(48, min(cinza.shape) // 8)
    res = detectar(cascata, cinza, tamanho_min=menor)
    dt = time.time() - t0
    ref = PipelineEmocoes().detectar_faces(cinza)
    log += ["=== 1. DETECTOR DE FACES (Viola-Jones) ===",
            f"Modelo: {len(cascata.estagios)} estágios, {cascata.total_fracos} classificadores fracos "
            f"(características de Haar), janela 24×24.",
            f"Escalas varridas: {len(res.escalas)} (de {res.escalas[0]:.2f} a {res.escalas[-1]:.2f}, fator 1,1)",
            f"Janelas avaliadas: {res.rastro.janelas_avaliadas}",
            f"Classificadores fracos calculados: {res.rastro.classificadores_avaliados} "
            f"(sem a cascata seriam {res.rastro.janelas_avaliadas * cascata.total_fracos})",
            "Funil (janelas que ENTRAM em cada estágio):"]
    for k, n in enumerate(res.rastro.sobreviventes):
        log.append(f"  estágio {k + 1:2d}: {n:7d} janelas ({len(cascata.estagios[k].theta):3d} classificadores)")
    log += [f"Janelas aprovadas nos 25 estágios, agrupadas: {res.caixas} (vizinhos: {res.vizinhos})",
            f"OpenCV (mesmo modelo, código C++): {ref}",
            f"Tempo da nossa versão em NumPy: {dt:.2f} s"]

    if res.caixas:
        x, y, w, h = res.caixas[0]
        rosto = cv2.resize(cinza[y:y + h, x:x + w], (24, 24), interpolation=cv2.INTER_AREA)
        somas_rosto = explicar_janela(cascata, rosto)
        # uma janela de fundo do mesmo tamanho, à direita do rosto (ou à esquerda)
        fx = x + 2 * w if x + 3 * w <= cinza.shape[1] else max(0, x - 2 * w)
        fundo = cv2.resize(cinza[y:y + h, fx:fx + w], (24, 24), interpolation=cv2.INTER_AREA)
        somas_fundo = explicar_janela(cascata, fundo)
        log += ["", "Soma dos votos H_k em cada estágio (aprova se H_k ≥ T_k):",
                "  estágio      T_k    rosto     fundo"]
        for k, est in enumerate(cascata.estagios):
            f = "" if np.isnan(somas_fundo[k]) else f"{somas_fundo[k]:9.3f}"
            log.append(f"  {k + 1:7d} {est.limiar:8.3f} {somas_rosto[k]:8.3f} {f}")
        reprovado = int(np.argmax(np.isnan(somas_fundo))) if np.isnan(somas_fundo).any() else None
        if reprovado is not None:
            log.append(f"  → a janela de fundo foi eliminada no estágio {reprovado} e não chega aos seguintes.")
        cv2.imwrite(str(pasta / "haar_estagio1_rosto.png"), desenhar_caracteristicas(cascata, rosto))
        cv2.imwrite(str(pasta / "haar_janela_fundo.png"), cv2.resize(fundo, (288, 288),
                                                                      interpolation=cv2.INTER_NEAREST))
        log.append("[imagem] haar_estagio1_rosto.png — as 4 primeiras características do estágio 1 sobre o rosto")

    # ---- 2. Classificador de emoções ------------------------------------------
    modelo = carregar_modelo(args.modelo) if args.modelo or config.MODELO_PADRAO.exists() else None
    pipe = PipelineEmocoes(modelo)
    resultados = pipe.processar(quadro, max_faces=1, suavizar=False)
    log += ["", "=== 2. CLASSIFICADOR DE EMOÇÕES ==="]
    if not resultados:
        log.append("Nenhum rosto para classificar.")
    elif modelo is None:
        log.append("Sem modelo treinado (rode calibrar ou treinar).")
    else:
        r = resultados[0]
        xv = hog(preparar_face(r.face))
        z = modelo.pca.transformar(xv[None])[0]
        escores = z @ modelo.clf.w + modelo.clf.b
        p = softmax(escores[None])[0]
        log += [f"Vetor HOG: {xv.size} valores (norma {np.linalg.norm(xv):.3f})",
                f"PCA: projeta em {z.size} componentes (z = Λ^-1/2 Vᵀ(x − μ)); primeiros: "
                + ", ".join(f"{v:+.2f}" for v in z[:5]),
                "Escores s_c = zᵀW_c + b_c e probabilidades P_c = e^(s_c) / Σ e^(s_j):",
                "  emoção       escore   e^escore   probabilidade"]
        exps = np.exp(escores - escores.max())
        for e, s_, ex, pc in sorted(zip(modelo.emocoes, escores, exps, p), key=lambda t: -t[3]):
            log.append(f"  {e:10s} {s_:8.3f} {ex:10.4f}   {pc * 100:6.1f}%")
        log.append(f"Decisão: {modelo.emocoes[int(np.argmax(p))]} "
                   f"({'confiança suficiente' if p.max() >= config.LIMIAR_CONFIANCA else 'abaixo do limiar de 40%: Não tenho certeza'})")

    (pasta / "explicacao.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))
    print(f"\nArquivos salvos em {pasta}")


def cmd_site(args) -> None:
    """Abre o site (pasta web/) no navegador, servido em localhost (ver abrir_site.py)."""
    from abrir_site import abrir

    abrir(args.porta, not args.sem_navegador)


# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    """Ponto de entrada da linha de comando: monta os subcomandos e despacha.

    Sem subcomando, abre o site (mesmo comportamento de `python main.py`).
    """
    # Consoles do Windows (cp1252) não têm θ, Σ etc.: troca por "?" em vez de falhar.
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(errors="replace")
    ap =argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="comando")

    t = sub.add_parser("treinar", help="treina o classificador a partir de uma base rotulada")
    t.add_argument("--dados", nargs="+", required=True, help="pasta(s) com subpastas por emoção ou fer2013.csv")
    t.add_argument("--csv-uso", default=None, help="no fer2013.csv: Training, PublicTest ou PrivateTest")
    t.add_argument("--limite-por-classe", type=int, default=None)
    t.add_argument("--validacao", type=float, default=0.1, help="fração separada para validação")
    t.add_argument("--epocas", type=int, default=60)
    t.add_argument("--taxa", type=float, default=0.01)
    t.add_argument("--saida", default=str(config.MODELO_PADRAO))
    t.set_defaults(func=cmd_treinar)

    a = sub.add_parser("avaliar", help="acurácia e matriz de confusão numa base de teste")
    a.add_argument("--dados", required=True)
    a.add_argument("--csv-uso", default=None)
    a.add_argument("--modelo", default=None)
    a.set_defaults(func=cmd_avaliar)

    c = sub.add_parser("calibrar", help="grava suas expressões pela webcam e treina um modelo pessoal")
    c.add_argument("--emocoes", default=None, help="lista separada por vírgulas")
    c.add_argument("--amostras", type=int, default=40)
    c.add_argument("--pasta", default=str(config.PASTA_DADOS / "calibracao"))
    c.add_argument("--extra", nargs="*", help="bases adicionais para treinar junto (ex.: fer2013/train)")
    c.add_argument("--camera", type=int, default=0)
    c.add_argument("--epocas", type=int, default=80)
    c.add_argument("--taxa", type=float, default=0.01)
    c.add_argument("--saida", default=str(config.MODELO_PADRAO))
    c.set_defaults(func=cmd_calibrar)

    v = sub.add_parser("camera", help="reconhecimento em tempo real e jogo 'Imite a emoção'")
    v.add_argument("--modelo", default=None)
    v.add_argument("--camera", type=int, default=0)
    v.set_defaults(func=cmd_camera)

    i = sub.add_parser("imagem", help="classifica as faces de uma foto")
    i.add_argument("arquivo")
    i.add_argument("--modelo", default=None)
    i.add_argument("--saida", default=None)
    i.set_defaults(func=cmd_imagem)

    d = sub.add_parser("demo", help="salva as etapas matemáticas do pipeline para uma foto")
    d.add_argument("arquivo")
    d.add_argument("--modelo", default=None)
    d.add_argument("--saida", default="saida_demo")
    d.set_defaults(func=cmd_demo)

    e = sub.add_parser("explicar", help="mostra com números como a IA detecta o rosto e decide a emoção")
    e.add_argument("arquivo")
    e.add_argument("--modelo", default=None)
    e.add_argument("--saida", default="saida_explicar")
    e.set_defaults(func=cmd_explicar)

    s = sub.add_parser("site", help="abre o site Espelho de Emoções no navegador (câmera, jogo e explicações)")
    s.add_argument("--porta", type=int, default=8000)
    s.add_argument("--sem-navegador", action="store_true", help="só inicia o servidor, sem abrir o navegador")
    s.set_defaults(func=cmd_site)

    args = ap.parse_args(argv)
    if args.comando is None:          # main(argv=[]) chamado por código: também abre o site
        from abrir_site import abrir

        abrir()
        return
    args.func(args)


if __name__ == "__main__":
    main()
