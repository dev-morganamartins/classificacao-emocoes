/* Interface do Espelho de Emoções: navegação, câmera/simulação, calibração, jogo e etapas. */
"use strict";

const EMOCOES = ["raiva", "nojo", "medo", "alegria", "tristeza", "surpresa", "neutro"];
const ROTULOS = { raiva: "Raiva", nojo: "Nojo", medo: "Medo", alegria: "Alegria", tristeza: "Tristeza", surpresa: "Surpresa", neutro: "Neutro" };
const FRASES = {
  raiva: "A pessoa está brava. As sobrancelhas descem.",
  nojo: "A pessoa não gostou de algo. O nariz enruga.",
  medo: "A pessoa está com medo. Os olhos ficam bem abertos.",
  alegria: "A pessoa está feliz. Ela está sorrindo.",
  tristeza: "A pessoa está triste. A boca vira para baixo.",
  surpresa: "A pessoa se surpreendeu. A boca e os olhos abrem.",
  neutro: "A pessoa está calma. O rosto está relaxado.",
};
const CORES = { raiva: [200, 110, 96], nojo: [120, 160, 110], medo: [150, 120, 170], alegria: [235, 200, 90], tristeza: [100, 150, 200], surpresa: [230, 170, 200], neutro: [180, 180, 180] };
const PADRAO_CALIBRACAO = ["alegria", "tristeza", "surpresa", "raiva", "neutro"];
const LIMIAR = 0.40;

const $ = (id) => document.getElementById(id);
const cor = (nome) => getComputedStyle(document.documentElement).getPropertyValue(nome).trim();
const rgb = (c) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
const hexParaRgb = (h) => { const m = h.replace("#", ""); return [0, 2, 4].map((i) => parseInt(m.slice(i, i + 2), 16)); };

// ============================================================ pictogramas
// Contorno pelo ponto médio, cor por flood fill, traços com a API do canvas.
function desenharPictograma(canvas, emocao) {
  const ctx = canvas.getContext("2d"), W = canvas.width;
  const fundo = hexParaRgb(cor("--superficie") || "#fbfcfd"), contorno = [45, 52, 60];
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = rgb(fundo); ctx.fillRect(0, 0, W, W);
  const c = Math.floor(W / 2), r = Math.floor(W * 0.42), k = W / 160, esp = Math.max(1, Math.round(1.2 * k));
  ctx.fillStyle = rgb(emocao ? contorno : [150, 140, 130]);
  for (const [x, y] of Visao.circuloPontoMedio(c, c, r)) ctx.fillRect(x - esp, y - esp, 2 * esp + 1, 2 * esp + 1);
  if (!emocao) {
    ctx.fillStyle = rgb([120, 112, 105]); ctx.font = `${Math.round(70 * k)}px Lexend, sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("?", c, c + 4 * k);
    return;
  }
  const dados = ctx.getImageData(0, 0, W, W);
  Visao.floodFill(dados, c, c, CORES[emocao]);
  ctx.putImageData(dados, 0, 0);
  const p = (x, y) => [c + x * k, c + y * k];
  ctx.strokeStyle = ctx.fillStyle = rgb(contorno);
  ctx.lineWidth = Math.max(2, 4 * k); ctx.lineCap = "round"; ctx.lineJoin = "round";
  const abertura = { surpresa: 1.6, medo: 1.5 }[emocao] || 1;
  for (const lx of [-25, 25]) { ctx.beginPath(); ctx.ellipse(...p(lx, -12), 7 * k, 7 * k * abertura, 0, 0, Math.PI * 2); ctx.fill(); }
  const sobr = { raiva: [10, -32], tristeza: [-9, -32], medo: [-8, -40], surpresa: [0, -42], nojo: [6, -32] }[emocao] || [0, -34];
  for (const s of [-1, 1]) {
    ctx.beginPath(); ctx.moveTo(...p(s * 40, sobr[1] - (sobr[0] < 0 ? sobr[0] : 0))); ctx.lineTo(...p(s * 12, sobr[1] + sobr[0])); ctx.stroke();
  }
  const g = Math.PI / 180;
  ctx.beginPath();
  if (emocao === "alegria") { ctx.ellipse(...p(0, 18), 30 * k, 20 * k, 0, 10 * g, 170 * g); ctx.stroke(); }
  else if (emocao === "tristeza") { ctx.ellipse(...p(0, 42), 26 * k, 14 * k, 0, 200 * g, 340 * g); ctx.stroke(); }
  else if (emocao === "surpresa") { ctx.ellipse(...p(0, 32), 12 * k, 16 * k, 0, 0, 2 * Math.PI); ctx.fill(); }
  else if (emocao === "medo") { ctx.ellipse(...p(0, 34), 20 * k, 9 * k, 0, 0, 2 * Math.PI); ctx.stroke(); }
  else if (emocao === "raiva") { ctx.moveTo(...p(-22, 36)); ctx.lineTo(...p(22, 36)); ctx.stroke(); }
  else if (emocao === "nojo") { ctx.moveTo(...p(-24, 36)); ctx.lineTo(...p(-8, 30)); ctx.lineTo(...p(8, 36)); ctx.lineTo(...p(24, 28)); ctx.stroke(); }
  else { ctx.moveTo(...p(-20, 32)); ctx.lineTo(...p(20, 32)); ctx.stroke(); }
}

/** Desenha a vitrine com os pictogramas de todas as emoções e o logo. */
function desenharVitrine() {
  const cv = $("vitrine"), ctx = cv.getContext("2d");
  const lado = 140, rotulo = 34, colunas = 4;
  cv.width = colunas * lado + (colunas - 1) * 20; cv.height = 2 * (lado + rotulo) + 10;
  ctx.fillStyle = cor("--superficie"); ctx.fillRect(0, 0, cv.width, cv.height);
  const off = document.createElement("canvas"); off.width = off.height = lado;
  EMOCOES.forEach((e, i) => {
    const linha = i < 4 ? 0 : 1, col = i < 4 ? i : i - 4;
    const x = col * (lado + 20) + (linha ? (lado + 20) / 2 : 0), y = linha * (lado + rotulo + 10);
    desenharPictograma(off, e);
    ctx.drawImage(off, x, y);
    ctx.fillStyle = cor("--tinta"); ctx.font = "600 17px Lexend, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(ROTULOS[e], x + lado / 2, y + lado + 22);
  });
  desenharPictograma($("logo"), "alegria");
}

// ============================================================== navegação
const PAGINAS = ["importancia", "experimente", "como-funciona"];
/** Mostra a página indicada no #hash da URL; na primeira visita a "Como funciona" calcula as etapas. */
function mostrarPagina() {
  const alvo = PAGINAS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "importancia";
  for (const p of PAGINAS) $("pagina-" + p).hidden = p !== alvo;
  document.querySelectorAll(".abas a").forEach((a) => { if (a.dataset.aba === alvo) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  if (alvo === "como-funciona") {
    if (!etapas.feito) rodarEtapas();
    else desenharDecisao($("e-decisao"), etapas.face);
  }
  window.scrollTo({ top: 0 });
}

// =========================================================== utilidades
/**
 * Pinta uma imagem em cinza {w, h, d} no canvas, ampliando-a ao tamanho dele.
 * Com `normalizar`, estica [mín, máx] para [0, 255] (útil para gradientes e integral).
 */
function pintarCinza(canvas, img, normalizar = false) {
  const off = document.createElement("canvas"); off.width = img.w; off.height = img.h;
  const octx = off.getContext("2d"), id = octx.createImageData(img.w, img.h);
  let min = 0, max = 255;
  if (normalizar) { min = Infinity; max = -Infinity; for (const v of img.d) { if (v < min) min = v; if (v > max) max = v; } }
  const esc = max > min ? 255 / (max - min) : 1;
  for (let i = 0; i < img.d.length; i++) {
    const v = Math.max(0, Math.min(255, (img.d[i] - min) * esc));
    id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = v; id.data[i * 4 + 3] = 255;
  }
  octx.putImageData(id, 0, 0);
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = img.w > 64;   // faces 48×48 aparecem com os pixels visíveis
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
}

/** Visualiza o HOG: em cada célula, um traço por intervalo na direção da borda, mais claro quanto maior o voto. */
function desenharHog(canvas, imgPrep) {
  const { cel, ny, nx, bins } = Visao.hogCelulas(imgPrep);
  const ctx = canvas.getContext("2d"), W = canvas.width, passo = W / nx;
  ctx.fillStyle = "#0d1419"; ctx.fillRect(0, 0, W, W);
  let max = 1e-9; for (const v of cel) if (v > max) max = v;
  ctx.lineWidth = Math.max(1, W / 192);
  for (let cy = 0; cy < ny; cy++) for (let cx = 0; cx < nx; cx++) {
    const mx = (cx + 0.5) * passo, my = (cy + 0.5) * passo;
    for (let k = 0; k < bins; k++) {
      const v = Math.sqrt(Math.max(0, cel[(cy * nx + cx) * bins + k]) / max);
      if (v < 0.05) continue;
      const t = (k + 0.5) * Math.PI / bins + Math.PI / 2, dx = Math.cos(t) * passo * 0.45, dy = Math.sin(t) * passo * 0.45;
      ctx.strokeStyle = `rgba(150, 205, 235, ${Math.min(1, v * 1.3)})`;
      ctx.beginPath(); ctx.moveTo(mx - dx, my - dy); ctx.lineTo(mx + dx, my + dy); ctx.stroke();
    }
  }
}

const fmtM = (M) => [[M[0], M[1], M[2]], [M[3], M[4], M[5]], [0, 0, 1]]
  .map((l) => "[ " + l.map((v) => v.toFixed(3).padStart(8)).join(" ") + " ]").join("\n");
const milhar = (n) => n.toLocaleString("pt-BR");

// ============================================================ experimente
const estado = {
  fonte: null, modo: "calibrar", video: null, foto: null, modelo: null,
  amostras: [], calib: null, suav: new Visao.Suavizador(0.35), jogo: null, simEmocao: "alegria",
  t0: performance.now(), fps: 0, ultimo: performance.now(), caixa: null, quadro: 0,
};
const proc = document.createElement("canvas"); proc.width = 320; proc.height = 240;
const pctx = proc.getContext("2d", { willReadFrequently: true });
const tela = $("tela"), tctx = tela.getContext("2d");

function emocoesAtivas() {
  if (estado.modelo) return estado.modelo.emocoes;
  return EMOCOES.filter((e) => e !== "nojo");
}

/** Troca o modo da aba Experimente (calibrar, reconhecer ou jogo) e atualiza os painéis. */
function escolherModo(modo) {
  estado.modo = modo;
  for (const m of ["calibrar", "reconhecer", "jogo"]) {
    $("m-" + m).setAttribute("aria-pressed", String(m === modo));
    $("v-" + m).hidden = m !== modo;
  }
  if (modo === "jogo" && !estado.jogo) novoJogo();
  $("simulacao").hidden = !(estado.fonte === "simulacao" && modo !== "calibrar");
  atualizarCalibracaoUI();
}

function montarChecks() {
  const box = $("calib-checks");
  EMOCOES.forEach((e) => {
    const id = "chk-" + e, l = document.createElement("label");
    l.htmlFor = id;
    l.innerHTML = `<input type="checkbox" id="${id}" ${PADRAO_CALIBRACAO.includes(e) ? "checked" : ""}> ${ROTULOS[e]}`;
    box.appendChild(l);
  });
  const sim = $("sim-botoes");
  EMOCOES.filter((e) => e !== "nojo").forEach((e) => {
    const b = document.createElement("button");
    b.textContent = ROTULOS[e]; b.setAttribute("aria-pressed", String(e === estado.simEmocao));
    b.onclick = () => { estado.simEmocao = e; sim.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); };
    sim.appendChild(b);
  });
}

/** Atualiza pictograma, textos, botão e barra de progresso da calibração conforme o estado. */
function atualizarCalibracaoUI() {
  const c = estado.calib;
  const gravar = $("gravar");
  if (estado.fonte === "simulacao") {
    desenharPictograma($("pic-calibrar"), null);
    $("calib-nome").textContent = "Precisa da câmera";
    $("calib-frase").textContent = "A foto de exemplo não muda de expressão. Use Reconhecer ou Jogo para ver a simulação.";
    gravar.disabled = true; return;
  }
  if (!c) {
    desenharPictograma($("pic-calibrar"), "alegria");
    $("calib-nome").textContent = estado.modelo ? "Modelo pronto" : "Calibração";
    $("calib-frase").textContent = estado.modelo
      ? "Você pode calibrar de novo a qualquer momento."
      : "Escolha as emoções, ligue a câmera e grave cada expressão (16 fotos cada).";
    gravar.textContent = estado.modelo ? "Calibrar de novo" : "Começar a calibração";
    gravar.disabled = estado.fonte !== "camera";
    $("calib-barra").style.width = "0%";
    return;
  }
  const e = c.lista[c.indice];
  desenharPictograma($("pic-calibrar"), e);
  $("calib-nome").textContent = `Faça: ${ROTULOS[e]}`;
  $("calib-frase").textContent = c.gravando
    ? `Gravando ${c.contagem}/${c.meta}. Mexa um pouco a cabeça.`
    : `Emoção ${c.indice + 1} de ${c.lista.length}. Faça a expressão e aperte Gravar.`;
  gravar.textContent = c.gravando ? "Gravando…" : "Gravar expressão";
  gravar.disabled = c.gravando;
  $("calib-barra").style.width = `${(100 * (c.indice + c.contagem / c.meta)) / c.lista.length}%`;
}

function cliqueGravar() {
  if (!estado.calib) {
    const lista = EMOCOES.filter((e) => $("chk-" + e).checked);
    if (lista.length < 2) { $("status").textContent = "Escolha pelo menos duas emoções."; return; }
    estado.calib = { lista, indice: 0, gravando: false, contagem: 0, meta: 16 };
    estado.amostras = [];
  } else {
    estado.calib.gravando = true; estado.calib.contagem = 0;
  }
  atualizarCalibracaoUI();
}

/**
 * Durante a gravação, a cada 3 quadros guarda o HOG da face e o da face
 * espelhada (aumento de dados). Ao completar todas as emoções, dispara o treino.
 */
function coletarAmostra(face8) {
  const c = estado.calib;
  if (!c || !c.gravando || estado.quadro % 3 !== 0) return;
  const rotulo = c.indice;
  estado.amostras.push({ x: Visao.hog(Visao.prepararFace(face8)), y: rotulo });
  estado.amostras.push({ x: Visao.hog(Visao.prepararFace(Visao.espelhar(face8))), y: rotulo });   // aumento por reflexão
  c.contagem++;
  if (c.contagem >= c.meta) {
    c.gravando = false; c.indice++;
    if (c.indice >= c.lista.length) { treinar(c.lista); return; }
  }
  atualizarCalibracaoUI();
}

/**
 * Treina o modelo pessoal no navegador: PCA sobre os vetores HOG gravados e
 * softmax sobre as projeções. Roda num setTimeout para a mensagem aparecer antes.
 */
function treinar(lista) {
  $("status").textContent = "Treinando: calculando autovetores (PCA) e ajustando a softmax…";
  estado.calib = null;
  setTimeout(() => {
    const t0 = performance.now();
    const X = estado.amostras.map((a) => Array.from(a.x)), y = estado.amostras.map((a) => a.y);
    const pca = Visao.ajustarPCA(X, 0.95, 40);
    const Z = X.map((x) => Visao.projetar(pca, x));
    const clf = Visao.treinarSoftmax(Z, y, lista.length, { epocas: 250, taxa: 0.02 });
    const acertos = Z.filter((z, i) => { const s = Visao.escores(clf, z); return s.indexOf(Math.max(...s)) === y[i]; }).length;
    estado.modelo = { emocoes: lista, pca, clf };
    if (etapas.feito) desenharDecisao($("e-decisao"), etapas.face);
    estado.suav.reiniciar(); estado.jogo = null;
    $("status").textContent = `Modelo treinado em ${((performance.now() - t0) / 1000).toFixed(1)} s: ${pca.comps.length} componentes do PCA (${(pca.variancia * 100).toFixed(0)}% da variância), acerto no treino ${(100 * acertos / Z.length).toFixed(0)}%.`;
    atualizarCalibracaoUI();
    escolherModo("reconhecer");
  }, 50);
}

/**
 * Probabilidades por emoção para o vetor HOG `x` (HOG → PCA → softmax).
 * Na simulação, sorteia valores com a emoção escolhida em destaque.
 * @returns {number[]|null} null se ainda não há modelo
 */
function probabilidades(x) {
  if (estado.fonte === "simulacao") {
    const lista = emocoesAtivas();
    return lista.map((e) => (e === estado.simEmocao ? 0.72 : 0.28 / (lista.length - 1)) * (0.85 + 0.3 * Math.random()))
      .map((v, _, a) => v / a.reduce((s, q) => s + q, 0));
  }
  if (!estado.modelo) return null;
  return Visao.softmax(Visao.escores(estado.modelo.clf, Visao.projetar(estado.modelo.pca, Array.from(x))));
}

/** Mostra a emoção mais provável (ou "Não tenho certeza" abaixo do LIMIAR) e as barras de probabilidade. */
function mostrarReconhecimento(P) {
  const lista = emocoesAtivas();
  if (!P) {
    desenharPictograma($("pic-reconhecer"), null);
    $("rec-nome").textContent = estado.modelo || estado.fonte === "simulacao" ? "Procurando um rosto" : "Sem modelo ainda";
    $("rec-frase").textContent = estado.modelo || estado.fonte === "simulacao" ? "Olhe para a câmera." : "Faça a calibração primeiro (aba Calibrar).";
    $("barras").innerHTML = "";
    return;
  }
  const i = P.indexOf(Math.max(...P)), e = lista[i], incerto = P[i] < LIMIAR;
  desenharPictograma($("pic-reconhecer"), incerto ? null : e);
  $("rec-nome").textContent = incerto ? "Não tenho certeza" : ROTULOS[e];
  $("rec-frase").textContent = incerto ? "Olhe de novo para o rosto da pessoa." : FRASES[e];
  const barras = $("barras");
  if (barras.children.length !== lista.length) {
    barras.innerHTML = "";
    lista.forEach((em) => {
      const d = document.createElement("div"); d.className = "barra";
      d.innerHTML = `<span>${ROTULOS[em]}</span><div class="trilho"><div class="cheio" style="background:${rgb(CORES[em])}"></div></div><span class="valor"></span>`;
      barras.appendChild(d);
    });
  }
  [...barras.children].forEach((d, j) => {
    d.querySelector(".cheio").style.width = `${(P[j] * 100).toFixed(0)}%`;
    d.querySelector(".valor").textContent = `${(P[j] * 100).toFixed(0)}%`;
  });
}

/** Sorteia uma nova emoção-alvo para o jogo, diferente da atual; `manter` conserva o placar. */
function novoJogo(manter) {
  const lista = emocoesAtivas(), atual = estado.jogo?.alvo;
  const opcoes = lista.filter((e) => e !== atual && e !== "nojo");
  estado.jogo = { alvo: opcoes[Math.floor(Math.random() * opcoes.length)] || lista[0], acertos: manter ? estado.jogo.acertos : 0, inicio: null, festa: 0 };
  desenharPictograma($("pic-jogo"), estado.jogo.alvo);
  $("jogo-nome").textContent = ROTULOS[estado.jogo.alvo];
  $("jogo-placar").textContent = `Acertos: ${estado.jogo.acertos}`;
}

/** Acerto = probabilidade do alvo ≥ 0,5 mantida por 1,5 s; depois comemora por 2 s e troca o alvo. */
function atualizarJogo(P) {
  const j = estado.jogo, agora = performance.now();
  if (!j) return;
  if (agora < j.festa) return;
  if (j.festa && agora >= j.festa) { j.festa = 0; novoJogo(true); return; }
  const lista = emocoesAtivas(), idx = lista.indexOf(j.alvo);
  const p = P && idx >= 0 ? P[idx] : 0;
  let prog = 0;
  if (p >= 0.5) {
    j.inicio = j.inicio || agora;
    prog = (agora - j.inicio) / 1500;
    if (prog >= 1) {
      j.acertos++; j.festa = agora + 2000; j.inicio = null;
      $("jogo-nome").textContent = "Muito bem!"; $("jogo-placar").textContent = `Acertos: ${j.acertos}`;
      $("jogo-barra").style.width = "100%"; return;
    }
  } else j.inicio = null;
  $("jogo-barra").style.width = `${Math.min(100, prog * 100)}%`;
}

/** Desenha o quadro atual no canvas de processamento: câmera espelhada ou a foto em movimento (simulação). */
function desenharFonte(t) {
  pctx.setTransform(1, 0, 0, 1, 0, 0);
  if (estado.fonte === "camera") {
    pctx.setTransform(-1, 0, 0, 1, proc.width, 0);   // espelho: x′ = W − x
    pctx.drawImage(estado.video, 0, 0, proc.width, proc.height);
  } else {
    pctx.fillStyle = "#c9c4bc"; pctx.fillRect(0, 0, proc.width, proc.height);
    // Webcam simulada: a foto se move por M = T(centro da tela) · R(θ) · S(s) · T(−centro do rosto)
    const th = 0.07 * Math.sin(t * 0.0009), s = 0.62 + 0.05 * Math.sin(t * 0.0006);
    const M = Visao.compor(Visao.T(160 + 18 * Math.sin(t * 0.0007), 112 + 8 * Math.cos(t * 0.0011)), Visao.R(th), Visao.E(s), Visao.T(-224, -160));
    pctx.setTransform(M[0], M[3], M[1], M[4], M[2], M[5]);
    pctx.drawImage(estado.foto, 0, 0);
  }
  pctx.setTransform(1, 0, 0, 1, 0, 0);
}

/**
 * Laço por quadro (requestAnimationFrame): cinza → Viola-Jones → recorte 48×48
 * → HOG → probabilidades suavizadas, e atualiza a tela conforme o modo.
 */
function ciclo(t) {
  if (!estado.fonte) return;
  if (estado.fonte === "camera" && estado.video.readyState < 2) { requestAnimationFrame(ciclo); return; }
  const inicio = performance.now();
  estado.quadro++;
  desenharFonte(t);
  const g = Visao.cinza(pctx.getImageData(0, 0, proc.width, proc.height));
  const g8 = Visao.arredondar(g);
  // Ao vivo: passo de 2 pixels e escalas 1,2ᵏ, para caber em um quadro de vídeo.
  const det = Visao.detectar(g8, { fator: 1.2, minVizinhos: 2, tamanhoMin: 40, passoFixo: 2 });
  // Se o rosto some em um quadro isolado, mantém a última caixa por até 8 quadros.
  if (det.caixas[0]) { estado.caixa = det.caixas[0]; estado.perdido = 0; }
  else if (estado.caixa && ++estado.perdido > 8) estado.caixa = null;
  const caixa = estado.caixa;
  tctx.drawImage(proc, 0, 0, tela.width, tela.height);

  let P = null;
  if (caixa) {
    const M = Visao.matrizRecorte(caixa);
    const face8 = Visao.arredondar(Visao.transformar(g, M, 48, 48));
    const prep = Visao.prepararFace(face8);
    const x = Visao.hog(prep);
    if (estado.modo === "calibrar") coletarAmostra(face8);
    P = probabilidades(x);
    if (P) P = estado.suav.atualizar(P);
    const lista = emocoesAtivas(), top = P ? lista[P.indexOf(Math.max(...P))] : null;
    const corCaixa = top && Math.max(...P) >= LIMIAR ? rgb(CORES[top]) : "#dcdcdc";
    tctx.lineWidth = 4; tctx.strokeStyle = corCaixa;
    tctx.strokeRect(caixa.x * 2, caixa.y * 2, caixa.w * 2, caixa.h * 2);
    if (estado.quadro % 2 === 0) {
      pintarCinza($("c-face"), face8);
      pintarCinza($("c-prep"), { w: 48, h: 48, d: prep.d.map((v) => v * 255) });
      desenharHog($("c-hog"), prep);
      $("c-matriz").textContent = fmtM(M);
    }
  } else estado.suav.reiniciar();

  if (estado.modo === "reconhecer") mostrarReconhecimento(P);
  if (estado.modo === "jogo") atualizarJogo(P);
  const ms = performance.now() - inicio;
  estado.fps = 0.9 * estado.fps + 0.1 * (1000 / Math.max(1, performance.now() - estado.ultimo));
  estado.ultimo = performance.now();
  $("c-detector").textContent = `${milhar(det.janelas)} janelas avaliadas, ${det.aprovadas} aprovadas nos 25 estágios, ${caixa ? "1 rosto" : "nenhum rosto"}. Quadro processado em ${ms.toFixed(0)} ms.`;
  $("selo").textContent = `${estado.fonte === "camera" ? "câmera" : "simulação"} · ${estado.fps.toFixed(0)} quadros/s`;
  requestAnimationFrame(ciclo);
}

/** Liga a câmera (getUserMedia) ou a simulação com a foto de exemplo e inicia o laço de quadros. */
async function iniciar(fonte) {
  await Visao.carregarCascata();
  if (fonte === "camera") {
    if (!navigator.mediaDevices?.getUserMedia) {
      $("status").textContent = "Este navegador não liberou a câmera. Abra o site pelo comando python main.py site (endereço localhost) ou use a simulação.";
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
      const v = document.createElement("video"); v.srcObject = stream; v.muted = true; v.playsInline = true; await v.play();
      estado.video = v;
    } catch (erro) {
      $("status").textContent = "Não foi possível abrir a câmera (permissão negada ou câmera em uso). Você pode usar a simulação.";
      return;
    }
  } else {
    estado.foto = await carregarImagem("dados/foto_exemplo.png");
  }
  estado.fonte = fonte;
  $("aviso").hidden = true; $("selo").hidden = false;
  $("status").textContent = fonte === "camera"
    ? "Câmera ligada. Comece pela calibração: grave cada expressão."
    : "Simulação ligada: a foto de exemplo se move como numa webcam.";
  escolherModo(fonte === "camera" ? "calibrar" : "reconhecer");
  requestAnimationFrame(ciclo);
}

function carregarImagem(src) {
  return new Promise((ok, erro) => { const i = new Image(); i.onload = () => ok(i); i.onerror = erro; i.src = src; });
}

// ========================================================= como funciona
const etapas = { feito: false, face: null };

/** Gráfico de barras em escala log: quantas janelas entram em cada estágio da cascata. */
function desenharFunil(canvas, funil) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  const m = { e: 64, d: 10, t: 14, b: 34 };
  ctx.clearRect(0, 0, W, H);
  const max = Math.max(...funil, 10), dec = Math.ceil(Math.log10(max));
  const y = (v) => H - m.b - (Math.log10(Math.max(v, 1)) / dec) * (H - m.t - m.b);
  ctx.font = "12px 'JetBrains Mono', monospace"; ctx.fillStyle = cor("--tinta-suave"); ctx.strokeStyle = cor("--linha");
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let d = 0; d <= dec; d++) {
    const v = 10 ** d, yy = y(v);
    ctx.beginPath(); ctx.moveTo(m.e, yy); ctx.lineTo(W - m.d, yy); ctx.lineWidth = 1; ctx.stroke();
    ctx.fillText(v >= 1e6 ? `${v / 1e6} mi` : v >= 1000 ? `${v / 1000} mil` : String(v), m.e - 8, yy);
  }
  const larg = (W - m.e - m.d) / funil.length;
  ctx.fillStyle = cor("--acento");
  funil.forEach((v, i) => { if (v > 0) ctx.fillRect(m.e + i * larg + 2, y(v), larg - 4, H - m.b - y(v)); });
  ctx.fillStyle = cor("--tinta-suave"); ctx.textAlign = "center"; ctx.textBaseline = "top";
  funil.forEach((_, i) => { if (i === 0 || (i + 1) % 5 === 0) ctx.fillText(String(i + 1), m.e + (i + 0.5) * larg, H - m.b + 6); });
  ctx.textAlign = "left"; ctx.fillText("estágio da cascata →", m.e, H - 14);
}

/** Gráfico didático da suavização exponencial: sinal ruidoso simulado vs. sinal suavizado e o limiar de 40%. */
function desenharSuavizacao(canvas) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  ctx.fillStyle = cor("--superficie"); ctx.fillRect(0, 0, W, H);
  let semente = 7; const aleat = () => (semente = (semente * 16807) % 2147483647) / 2147483647;
  const s = new Visao.Suavizador(0.35), pts = [];
  for (let t = 0; t < 60; t++) {
    const real = t < 30 ? 0.25 : 0.75, bruto = Math.min(1, Math.max(0, real + (aleat() - 0.5) * 0.6));
    pts.push([bruto, s.atualizar([bruto, 1 - bruto])[0]]);
  }
  const x = (t) => 14 + (t / 59) * (W - 28), y = (v) => H - 16 - v * (H - 32);
  ctx.strokeStyle = cor("--linha"); ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(14, y(0.4)); ctx.lineTo(W - 14, y(0.4)); ctx.stroke(); ctx.setLineDash([]);
  for (const [k, estilo, lw] of [[0, cor("--linha"), 1.5], [1, cor("--acento"), 3]]) {
    ctx.strokeStyle = estilo; ctx.lineWidth = lw; ctx.beginPath();
    pts.forEach((p, t) => (t ? ctx.lineTo(x(t), y(p[k])) : ctx.moveTo(x(t), y(p[k])))); ctx.stroke();
  }
  ctx.fillStyle = cor("--tinta-suave"); ctx.font = "12px 'JetBrains Mono', monospace"; ctx.fillText("limiar 40%", 18, y(0.4) - 6);
}

/** Barras de probabilidade do modelo atual para a face da foto (ou aviso se não há modelo). */
function desenharDecisao(canvas, face8) {
  const ctx = canvas.getContext("2d"), W = canvas.width;
  ctx.fillStyle = cor("--superficie"); ctx.fillRect(0, 0, W, W);
  ctx.fillStyle = cor("--tinta-suave"); ctx.font = "15px 'Atkinson Hyperlegible', sans-serif"; ctx.textAlign = "center";
  if (!face8) {
    const linhas = ["Não encontrei um rosto", "nesta foto de exemplo.", "Use uma foto com o rosto", "visível para ver as etapas."];
    linhas.forEach((l, i) => ctx.fillText(l, W / 2, W / 2 - 36 + i * 24));
    return;
  }
  if (!estado.modelo) {
    const linhas = ["Foto preparada.", "Faça a calibração na aba", "Experimente e volte aqui", "para ver a estimativa", "para cada emoção."];
    linhas.forEach((l, i) => ctx.fillText(l, W / 2, W / 2 - 48 + i * 24));
    return;
  }
  const P = Visao.softmax(Visao.escores(estado.modelo.clf, Visao.projetar(estado.modelo.pca, Array.from(Visao.hog(Visao.prepararFace(face8))))));
  const lista = estado.modelo.emocoes, h = (W - 30) / lista.length;
  ctx.textAlign = "left"; ctx.font = "13px 'Atkinson Hyperlegible', sans-serif";
  lista.forEach((e, i) => {
    const yy = 15 + i * h;
    ctx.fillStyle = cor("--tinta"); ctx.fillText(ROTULOS[e], 8, yy + h / 2);
    ctx.fillStyle = cor("--superficie-2"); ctx.fillRect(82, yy + h / 2 - 8, W - 130, 12);
    ctx.fillStyle = rgb(CORES[e]); ctx.fillRect(82, yy + h / 2 - 8, (W - 130) * P[i], 12);
    ctx.fillStyle = cor("--tinta-suave"); ctx.fillText(`${(P[i] * 100).toFixed(0)}%`, W - 42, yy + h / 2);
  });
}

/**
 * Página "Como funciona": aplica cada etapa a uma foto (exemplo ou enviada)
 * e desenha cinza, Sobel, imagem integral, detecção, funil, face, HOG e decisão.
 */
async function rodarEtapas(imagem) {
  etapas.feito = true;
  const st = $("status-etapas");
  st.textContent = "Calculando as etapas…";
  await Visao.carregarCascata();
  const img = imagem || await carregarImagem("dados/foto_exemplo.png");
  await new Promise((r) => setTimeout(r, 30));
  const esc = Math.min(1, 640 / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.round(img.naturalWidth * esc), h = Math.round(img.naturalHeight * esc);
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true }); ctx.drawImage(img, 0, 0, w, h);
  const g = Visao.cinza(ctx.getImageData(0, 0, w, h)), g8 = Visao.arredondar(g);

  const quadrado = (canvas) => { canvas.height = Math.round(canvas.width * h / w); };
  for (const id of ["e-original", "e-sobel", "e-integral", "e-deteccao"]) quadrado($(id));
  pintarCinza($("e-original"), g8);
  const { mag } = Visao.gradientes(g);
  pintarCinza($("e-sobel"), mag, true);
  const I = Visao.integral(g), integ = Visao.nova(w, h);
  for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) integ.d[yy * w + xx] = I.S[(yy + 1) * I.W + xx + 1];
  pintarCinza($("e-integral"), integ, true);

  const t0 = performance.now();
  const det = Visao.detectar(g8, { fator: 1.1, minVizinhos: 5, tamanhoMin: Math.max(48, Math.floor(Math.min(w, h) / 8)) });
  const ms = performance.now() - t0;
  const dc = $("e-deteccao"), dctx = dc.getContext("2d"), k = dc.width / w;
  dctx.drawImage(c, 0, 0, dc.width, dc.height);
  const caixa = det.caixas[0];
  if (caixa) { dctx.lineWidth = 3; dctx.strokeStyle = "#e7b94a"; dctx.strokeRect(caixa.x * k, caixa.y * k, caixa.w * k, caixa.h * k); }
  const dd = $("d-deteccao");
  dd.innerHTML = "";
  const itens = [["janelas avaliadas", milhar(det.janelas)], ["escalas", det.escalas], ["passam no estágio 1", milhar(det.funil[1] || 0)],
    ["passam nos 25", det.aprovadas], ["rostos após agrupar", det.caixas.length], ["tempo", `${(ms / 1000).toFixed(2)} s`]];
  if (caixa) itens.push(["caixa", `(${caixa.x}, ${caixa.y}, ${caixa.w}, ${caixa.h})`]);
  for (const [r, v] of itens) { const s = document.createElement("span"); s.innerHTML = `${r}: <b></b>`; s.querySelector("b").textContent = v; dd.appendChild(s); }
  desenharFunil($("e-funil"), det.funil);

  if (caixa) {
    const M = Visao.matrizRecorte(caixa);
    const face8 = Visao.arredondar(Visao.transformar(g, M, 48, 48)), prep = Visao.prepararFace(face8);
    etapas.face = face8;
    pintarCinza($("e-face"), face8);
    pintarCinza($("e-prep"), { w: 48, h: 48, d: prep.d.map((v) => v * 255) });
    desenharHog($("e-hog"), prep);
    const x = Visao.hog(prep);
    $("d-matriz").textContent = fmtM(M);
    $("d-hog").textContent = `${x.length} valores · norma ‖x‖ = ${Math.hypot(...x).toFixed(3)} · primeiros: ${Array.from(x.slice(0, 4)).map((v) => v.toFixed(3)).join("  ")}`;
    desenharDecisao($("e-decisao"), face8);
    st.textContent = `Pronto: rosto encontrado em ${(ms / 1000).toFixed(2)} s. Todas as contas foram feitas no seu navegador.`;
  } else {
    etapas.face = null;
    st.textContent = "Nenhum rosto encontrado nesta foto. Tente uma foto de frente, com o rosto bem iluminado.";
    desenharDecisao($("e-decisao"), null);
  }
  desenharSuavizacao($("e-suave"));
}

// ================================================================ início
/** Prepara a página: desenhos iniciais, navegação por #hash e eventos dos botões. */
function iniciarPagina() {
  desenharVitrine();
  montarChecks();
  escolherModo("calibrar");
  mostrarReconhecimento(null);
  window.addEventListener("hashchange", mostrarPagina);
  mostrarPagina();
  $("ligar").onclick = () => iniciar("camera");
  $("simular").onclick = () => iniciar("simulacao");
  $("m-calibrar").onclick = () => escolherModo("calibrar");
  $("m-reconhecer").onclick = () => escolherModo("reconhecer");
  $("m-jogo").onclick = () => escolherModo("jogo");
  $("gravar").onclick = cliqueGravar;
  $("jogo-proxima").onclick = () => novoJogo(true);
  $("usar-exemplo").onclick = () => rodarEtapas();
  $("enviar-foto").onchange = async (ev) => {
    const arq = ev.target.files[0];
    if (!arq) return;
    const url = URL.createObjectURL(arq);
    try { await rodarEtapas(await carregarImagem(url)); } finally { URL.revokeObjectURL(url); }
  };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { desenharVitrine(); if (etapas.feito) desenharSuavizacao($("e-suave")); });
}
iniciarPagina();
