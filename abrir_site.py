"""Abre o site Espelho de Emoções no navegador.

    python abrir_site.py

Usa só a biblioteca padrão do Python: não precisa instalar nada antes.
O site é servido em http://localhost, o único tipo de endereço local em que
o navegador libera a câmera.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import sys
import webbrowser
from pathlib import Path

PASTA_SITE = Path(__file__).resolve().parent / "web"


class _ManipuladorSilencioso(http.server.SimpleHTTPRequestHandler):
    """Serve os arquivos do site sem imprimir cada requisição no terminal."""

    def log_message(self, *args) -> None:
        pass


def abrir(porta: int = 8000, abrir_navegador: bool = True) -> None:
    """Serve a pasta web/ em 127.0.0.1 e abre o navegador.

    Se a porta estiver ocupada, tenta as 19 seguintes. Bloqueia até Ctrl+C.
    """
    if not (PASTA_SITE / "index.html").exists():
        sys.exit(f"Site não encontrado em {PASTA_SITE}")
    manipulador = functools.partial(_ManipuladorSilencioso, directory=str(PASTA_SITE))
    servidor = None
    for tentativa in range(porta, porta + 20):
        try:
            servidor = http.server.ThreadingHTTPServer(("127.0.0.1", tentativa), manipulador)
            break
        except OSError:
            continue
    if servidor is None:
        sys.exit("Nenhuma porta livre encontrada.")
    endereco = f"http://localhost:{servidor.server_address[1]}/"
    print(f"Espelho de Emoções aberto em {endereco}")
    print("Deixe esta janela aberta enquanto usa o site. Para fechar, aperte Ctrl+C.")
    if abrir_navegador:
        webbrowser.open(endereco)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nSite fechado.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Abre o site Espelho de Emoções no navegador.")
    ap.add_argument("--porta", type=int, default=8000)
    ap.add_argument("--sem-navegador", action="store_true", help="só inicia o servidor, sem abrir o navegador")
    args = ap.parse_args()
    abrir(args.porta, not args.sem_navegador)
