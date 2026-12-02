/* Motor de visão do site — porta em JavaScript do pacote Python emocoes/.
 *
 * Tudo aqui é calculado à mão, como no protótipo em Python:
 *   cinza (produto escalar), imagem integral (recorrência), Viola-Jones,
 *   matrizes homogêneas + interpolação bilinear, equalização (CDF),
 *   convolução (Gauss e Sobel), HOG, PCA (autovetores), softmax e
 *   suavização exponencial. Nenhuma imagem sai do navegador.
 */
"use strict";

const Visao = (() => {
  const LADO = 48;            // face normalizada 48×48
  const JANELA = 24;          // janela do detector

  // ------------------------------------------------------------------ imagem
  // Imagem em tons de cinza: {w, h, d: Float64Array}
  function nova(w, h) { return { w, h, d: new Float64Array(w * h) }; }

  // Y = 0,299 R + 0,587 G + 0,114 B  (produto escalar w·p)
  function cinza(imageData) {
    const { width: w, height: h, data } = imageData;
    const img = nova(w, h);
    for (let i = 0, p = 0; i < w * h; i++, p += 4) {
      img.d[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }
    return img;
  }

  function arredondar(img) {
    const r = nova(img.w, img.h);
    for (let i = 0; i < img.d.length; i++) r.d[i] = Math.min(255, Math.max(0, Math.round(img.d[i])));
    return r;
  }

  // ------------------------------------------------------- imagem integral
  // S(y,x) = I(y-1,x-1) + S(y-1,x) + S(y,x-1) - S(y-1,x-1), com borda de zeros
  function integral(img, quadrado = false) {
    const W = img.w + 1, H = img.h + 1, S = new Float64Array(W * H);
    for (let y = 1; y < H; y++) {
      let linha = 0;
      for (let x = 1; x < W; x++) {
        const v = img.d[(y - 1) * img.w + (x - 1)];
        linha += quadrado ? v * v : v;
        S[y * W + x] = S[(y - 1) * W + x] + linha;   // mesma recorrência, linha a linha
      }
    }
    return { W, H, S };
  }

  function somaRet(I, x, y, w, h) {
    const S = I.S, W = I.W;
    return S[(y + h) * W + x + w] - S[y * W + x + w] - S[(y + h) * W + x] + S[y * W + x];
  }

  // ------------------------------------------------ matrizes homogêneas 3×3
  // Guardadas como [a, b, c, d, e, f] = [[a, b, c], [d, e, f], [0, 0, 1]]
  const T = (tx, ty) => [1, 0, tx, 0, 1, ty];
  const E = (sx, sy = sx) => [sx, 0, 0, 0, sy, 0];
  const R = (t) => [Math.cos(t), -Math.sin(t), 0, Math.sin(t), Math.cos(t), 0];
  function mult(A, B) {
    return [A[0] * B[0] + A[1] * B[3], A[0] * B[1] + A[1] * B[4], A[0] * B[2] + A[1] * B[5] + A[2],
            A[3] * B[0] + A[4] * B[3], A[3] * B[1] + A[4] * B[4], A[3] * B[2] + A[4] * B[5] + A[5]];
  }
  const compor = (...Ms) => Ms.reduce(mult);
  function inversa(M) {
    const [a, b, c, d, e, f] = M, det = a * e - b * d;
    return [e / det, -b / det, (b * f - c * e) / det, -d / det, a / det, (c * d - a * f) / det];
  }

  // Mapeamento inverso: p = M⁻¹ p', amostra bilinear (fora da imagem = 0)
  function transformar(img, M, lw, lh) {
    const Mi = inversa(M), out = nova(lw, lh), { w, h, d } = img;
    const px = (x, y) => (x < 0 || y < 0 || x >= w || y >= h) ? 0 : d[y * w + x];
    for (let yy = 0; yy < lh; yy++) {
      for (let xx = 0; xx < lw; xx++) {
        const x = Mi[0] * xx + Mi[1] * yy + Mi[2], y = Mi[3] * xx + Mi[4] * yy + Mi[5];
        const x0 = Math.floor(x), y0 = Math.floor(y), a = x - x0, b = y - y0;
        if (x0 < -1 || y0 < -1 || x0 > w - 1 || y0 > h - 1) continue;
        out.d[yy * lw + xx] = (1 - a) * (1 - b) * px(x0, y0) + a * (1 - b) * px(x0 + 1, y0)
                            + (1 - a) * b * px(x0, y0 + 1) + a * b * px(x0 + 1, y0 + 1);
      }
    }
    return out;
  }

  // Redução por fator s: x = (x' + ½)·s − ½  ⇔  M = T(−½)·S(1/s)·T(½)
  function reescalar(img, s) {
    const lw = Math.round(img.w / s), lh = Math.round(img.h / s);
    return transformar(img, compor(T(-0.5, -0.5), E(1 / s), T(0.5, 0.5)), lw, lh);
  }

  // ------------------------------------------- equalização e convolução
  function equalizar(img) {           // img com valores inteiros 0..255
    const hist = new Float64Array(256);
    for (const v of img.d) hist[v | 0]++;
    const cdf = new Float64Array(256);
    cdf[0] = hist[0];
    for (let k = 1; k < 256; k++) cdf[k] = cdf[k - 1] + hist[k];   // C(k) = C(k−1) + h(k)
    let cmin = 0;
    for (let k = 0; k < 256; k++) if (cdf[k] > 0) { cmin = cdf[k]; break; }
    const N = cdf[255], out = nova(img.w, img.h);
    if (N === cmin) { out.d.set(img.d); return out; }
    for (let i = 0; i < img.d.length; i++) {
      out.d[i] = Math.round((cdf[img.d[i] | 0] - cmin) / (N - cmin) * 255);
    }
    return out;
  }

  function convoluir(img, K) {        // K 3×3 em ordem de linhas; borda refletida
    const { w, h, d } = img, out = nova(w, h);
    const Kr = [K[8], K[7], K[6], K[5], K[4], K[3], K[2], K[1], K[0]];   // girada 180°
    const rx = (x) => x < 0 ? -x : (x >= w ? 2 * w - 2 - x : x);
    const ry = (y) => y < 0 ? -y : (y >= h ? 2 * h - 2 - y : y);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += Kr[i * 3 + j] * d[ry(y + i - 1) * w + rx(x + j - 1)];
        out.d[y * w + x] = s;
      }
    }
    return out;
  }

  function gauss3(sigma) {             // G = g gᵀ (posto 1)
    const g = [-1, 0, 1].map((x) => Math.exp(-(x * x) / (2 * sigma * sigma)));
    const s = g[0] + g[1] + g[2];
    const n = g.map((v) => v / s), K = [];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) K.push(n[i] * n[j]);
    return K;
  }
  const GAUSS = gauss3(0.8);
  const SOBEL_X = [1, 0, -1, 2, 0, -2, 1, 0, -1];   // [1 2 1]ᵀ [1 0 −1]
  const SOBEL_Y = [1, 2, 1, 0, 0, 0, -1, -2, -1];

  function gradientes(img) {
    const gx = convoluir(img, SOBEL_X), gy = convoluir(img, SOBEL_Y), mag = nova(img.w, img.h);
    for (let i = 0; i < mag.d.length; i++) mag.d[i] = Math.hypot(gx.d[i], gy.d[i]);
    return { gx, gy, mag };
  }

  // ----------------------------------------------------- face 48×48 + HOG
  function matrizRecorte(c) {          // M = T(24,24)·S(48/w)·T(−centro)
    return compor(T(LADO / 2, LADO / 2), E(LADO / c.w), T(-(c.x + c.w / 2), -(c.y + c.h / 2)));
  }

  /**
   * Normaliza a face 48×48 como no Python: equaliza o histograma, suaviza com
   * Gauss 3×3 e escala para [0, 1]. Usada igual no treino e no reconhecimento.
   */
  function prepararFace(face48) {
    const eq = equalizar(arredondar(face48));
    const g = convoluir(eq, GAUSS);
    for (let i = 0; i < g.d.length; i++) g.d[i] /= 255;
    return g;
  }

  /**
   * Histogramas de orientação por célula (HOG, etapa 1).
   * Cada pixel vota com |∇I| nos dois intervalos de ângulo vizinhos (interpolação
   * linear, orientação sem sinal em [0, π)).
   * @returns {{cel: Float64Array, ny: number, nx: number, bins: number}}
   */
  function hogCelulas(img, celula = 6, bins = 9) {
    const { gx, gy } = gradientes(img), { w, h } = img;
    const ny = Math.floor(h / celula), nx = Math.floor(w / celula);
    const cel = new Float64Array(ny * nx * bins);
    const larg = Math.PI / bins;
    for (let y = 0; y < ny * celula; y++) {
      for (let x = 0; x < nx * celula; x++) {
        const i = y * w + x, mag = Math.hypot(gx.d[i], gy.d[i]);
        let ang = Math.atan2(gy.d[i], gx.d[i]) % Math.PI;
        if (ang < 0) ang += Math.PI;
        const pos = ang / larg - 0.5, f0 = Math.floor(pos), frac = pos - f0;
        const b0 = ((f0 % bins) + bins) % bins, b1 = (b0 + 1) % bins;
        const base = (Math.floor(y / celula) * nx + Math.floor(x / celula)) * bins;
        cel[base + b0] += mag * (1 - frac);
        cel[base + b1] += mag * frac;
      }
    }
    return { cel, ny, nx, bins };
  }

  /**
   * Vetor HOG: blocos 2×2 de células sobrepostos, normalização L2-Hys
   * (L2 → satura em 0,2 → L2 de novo) e concatenação.
   */
  function hog(img) {                   // 7×7 blocos × 2×2 células × 9 = 1764
    const { cel, ny, nx, bins } = hogCelulas(img);
    const v = new Float64Array((ny - 1) * (nx - 1) * 4 * bins);
    let o = 0;
    const eps2 = 1e-12;
    for (let by = 0; by < ny - 1; by++) {
      for (let bx = 0; bx < nx - 1; bx++) {
        const bloco = new Float64Array(4 * bins);
        for (let k = 0; k < bins; k++) {
          for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
            bloco[k * 4 + dy * 2 + dx] = cel[((by + dy) * nx + (bx + dx)) * bins + k];
          }
        }
        let n = Math.sqrt(bloco.reduce((s, q) => s + q * q, 0) + eps2);
        for (let i = 0; i < bloco.length; i++) bloco[i] = Math.min(bloco[i] / n, 0.2);   // L2-Hys
        n = Math.sqrt(bloco.reduce((s, q) => s + q * q, 0) + eps2);
        for (let i = 0; i < bloco.length; i++) v[o++] = bloco[i] / n;
      }
    }
    return v;
  }

  function espelhar(img) {              // F = T(W−1, 0)·diag(−1, 1, 1)
    return transformar(img, compor(T(img.w - 1, 0), E(-1, 1)), img.w, img.h);
  }

  // ------------------------------------------------------------ Viola-Jones
  let cascata = null;
  /**
   * Carrega (uma vez) a cascata Haar exportada em JSON e calcula o índice do
   * primeiro classificador fraco de cada estágio.
   */
  async function carregarCascata(url = "dados/cascata_face.json") {
    if (cascata) return cascata;
    const j = await (await fetch(url)).json();
    cascata = { ...j, retangulos: Float64Array.from(j.retangulos) };
    let ini = 0;
    cascata.inicio = j.estagios.map(([, n]) => { const i = ini; ini += n; return i; });
    return cascata;
  }

  // Roda a cascata em UMA janela (x, y) de uma imagem já integrada.
  // Devolve quantos estágios a janela passou; se `somas` for dado, guarda H_k.
  function avaliarJanela(I, I2, x, y, somas) {
    const c = cascata, ret = c.retangulos;
    const area = 484;
    const s = somaRet(I, x + 1, y + 1, 22, 22), s2 = somaRet(I2, x + 1, y + 1, 22, 22);
    const nf = area * s2 - s * s, inv = 1 / (nf > 0 ? Math.sqrt(nf) : 1);
    for (let k = 0; k < c.estagios.length; k++) {
      const [limiar, n] = c.estagios[k], i0 = c.inicio[k];
      let H = 0;
      for (let q = i0; q < i0 + n; q++) {
        const j = c.caracteristica[q] * 15;
        let f = 0;
        for (let r = 0; r < 3; r++) {
          const peso = ret[j + r * 5 + 4];
          if (peso !== 0) f += peso * somaRet(I, x + ret[j + r * 5], y + ret[j + r * 5 + 1], ret[j + r * 5 + 2], ret[j + r * 5 + 3]);
        }
        H += f * inv < c.theta[q] ? c.a[q] : c.b[q];
      }
      if (somas) somas.push(H);
      if (H < limiar) return k;
    }
    return c.estagios.length;
  }

  /**
   * Junta caixas parecidas (regra do cv2.groupRectangles) com union-find,
   * descarta grupos com até `minViz` membros e caixas contidas em outras mais
   * votadas. Devolve as caixas médias, da maior para a menor.
   */
  function agrupar(caixas, minViz, eps = 0.2) {
    const n = caixas.length, pai = [...Array(n).keys()];
    const raiz = (i) => { while (pai[i] !== i) { pai[i] = pai[pai[i]]; i = pai[i]; } return i; };
    const parecidas = (a, b) => {
      const d = eps * (Math.min(a.w, b.w) + Math.min(a.h, b.h)) * 0.5;
      return Math.abs(a.x - b.x) <= d && Math.abs(a.y - b.y) <= d &&
             Math.abs(a.x + a.w - b.x - b.w) <= d && Math.abs(a.y + a.h - b.y - b.h) <= d;
    };
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (parecidas(caixas[i], caixas[j])) pai[raiz(i)] = raiz(j);
    const grupos = new Map();
    caixas.forEach((c, i) => { const r = raiz(i); if (!grupos.has(r)) grupos.set(r, []); grupos.get(r).push(c); });
    const medias = [];
    for (const m of grupos.values()) {
      if (m.length <= minViz) continue;
      const media = (k) => Math.round(m.reduce((s, c) => s + c[k], 0) / m.length);
      medias.push({ x: media("x"), y: media("y"), w: media("w"), h: media("h"), vizinhos: m.length });
    }
    return medias.filter((a) => !medias.some((b) => b !== a && b.vizinhos >= Math.max(3, a.vizinhos) &&
      a.x >= b.x - b.w * eps && a.y >= b.y - b.h * eps && a.x + a.w <= b.x + b.w * (1 + eps) && a.y + a.h <= b.y + b.h * (1 + eps)))
      .sort((p, q) => q.w * q.h - p.w * p.h);
  }

  // Varredura multiescala: janelas 24×24 em escalas s_k = fator^k
  function detectar(imgU8, { fator = 1.1, minVizinhos = 5, tamanhoMin = 48, passoFixo = 0 } = {}) {
    const nEst = cascata.estagios.length, funil = new Array(nEst).fill(0), brutas = [];
    let janelas = 0, escalas = 0;
    for (let s = 1; Math.round(JANELA * s) <= Math.min(imgU8.w, imgU8.h); s *= fator) {
      const lado = Math.round(JANELA * s);
      if (lado < tamanhoMin) continue;
      const esc = s === 1 ? imgU8 : reescalar(imgU8, s);
      if (esc.w <= JANELA || esc.h <= JANELA) continue;
      const I = integral(esc), I2 = integral(esc, true), passo = passoFixo || (s > 2 ? 1 : 2);
      escalas++;
      for (let y = 0; y < esc.h - JANELA; y += passo) {
        for (let x = 0; x < esc.w - JANELA; x += passo) {
          janelas++;
          const k = avaliarJanela(I, I2, x, y);
          for (let q = 0; q <= Math.min(k, nEst - 1); q++) funil[q]++;
          if (k === nEst) brutas.push({ x: Math.round(x * s), y: Math.round(y * s), w: lado, h: lado });
        }
      }
    }
    return { caixas: agrupar(brutas, minVizinhos), funil, janelas, escalas, aprovadas: brutas.length };
  }

  // -------------------------------------------- PCA (pelo truque de Gram)
  // Autovalores/autovetores de matriz simétrica pelo método de Jacobi.
  function jacobi(A, n) {
    const V = new Float64Array(n * n);
    for (let i = 0; i < n; i++) V[i * n + i] = 1;
    for (let varredura = 0; varredura < 60; varredura++) {
      let fora = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) fora += A[p * n + q] ** 2;
      if (fora < 1e-18) break;
      for (let p = 0; p < n - 1; p++) {
        for (let q = p + 1; q < n; q++) {
          const apq = A[p * n + q];
          if (Math.abs(apq) < 1e-15) continue;
          const theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
          const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
          const c = 1 / Math.sqrt(t * t + 1), s = t * c;
          for (let k = 0; k < n; k++) {
            const akp = A[k * n + p], akq = A[k * n + q];
            A[k * n + p] = c * akp - s * akq; A[k * n + q] = s * akp + c * akq;
          }
          for (let k = 0; k < n; k++) {
            const apk = A[p * n + k], aqk = A[q * n + k];
            A[p * n + k] = c * apk - s * aqk; A[q * n + k] = s * apk + c * aqk;
          }
          for (let k = 0; k < n; k++) {
            const vkp = V[k * n + p], vkq = V[k * n + q];
            V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq;
          }
        }
      }
    }
    const val = Array.from({ length: n }, (_, i) => A[i * n + i]);
    return { val, V };
  }

  // C = Xcᵀ Xc /(n−1) tem os mesmos autovalores não nulos de G = Xc Xcᵀ /(n−1);
  // se G u = λ u, então v = Xcᵀ u / ‖Xcᵀ u‖ é autovetor de C.
  function ajustarPCA(X, variancia = 0.95, maxK = 60) {
    const n = X.length, d = X[0].length, mu = new Float64Array(d);
    for (const x of X) for (let j = 0; j < d; j++) mu[j] += x[j] / n;
    const Xc = X.map((x) => x.map((v, j) => v - mu[j]));
    const G = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let k = i; k < n; k++) {
      let s = 0;
      for (let j = 0; j < d; j++) s += Xc[i][j] * Xc[k][j];
      G[i * n + k] = G[k * n + i] = s / (n - 1);
    }
    const { val, V } = jacobi(G, n);
    const ordem = [...val.keys()].sort((a, b) => val[b] - val[a]);
    const total = val.reduce((s, v) => s + Math.max(v, 0), 0);
    let acum = 0, k = 0;
    while (k < ordem.length && k < maxK && k < n - 1) { acum += Math.max(val[ordem[k]], 0); k++; if (acum / total >= variancia) break; }
    const comps = [], lams = [];
    for (let c = 0; c < k; c++) {
      const i = ordem[c], v = new Float64Array(d);
      for (let a = 0; a < n; a++) { const u = V[a * n + i]; for (let j = 0; j < d; j++) v[j] += Xc[a][j] * u; }
      const norma = Math.hypot(...v);
      if (norma < 1e-12) break;
      for (let j = 0; j < d; j++) v[j] /= norma;
      comps.push(v); lams.push(Math.max(val[i], 1e-8));
    }
    return { mu, comps, lams, variancia: lams.reduce((s, v) => s + v, 0) / total };
  }

  function projetar(pca, x) {           // z = Λ^−½ Vᵀ (x − μ)
    return pca.comps.map((v, c) => {
      let s = 0;
      for (let j = 0; j < v.length; j++) s += (x[j] - pca.mu[j]) * v[j];
      return s / Math.sqrt(pca.lams[c]);
    });
  }

  // ------------------------------------------------------ regressão softmax
  function softmax(s) {
    const m = Math.max(...s), e = s.map((v) => Math.exp(v - m)), t = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / t);
  }

  /**
   * Treina a regressão softmax por gradiente em lote completo com Adam e L2.
   * @param {number[][]} Z amostras já projetadas pelo PCA
   * @param {number[]} y índice da classe de cada amostra
   * @param {number} K número de classes
   * @returns {{W: Float64Array[], b: Float64Array, K: number}}
   */
  function treinarSoftmax(Z, y, K, { epocas = 200, taxa = 0.02, lambda = 1e-3 } = {}) {
    const n = Z.length, k = Z[0].length;
    const W = Array.from({ length: k }, () => new Float64Array(K).map(() => (Math.random() - 0.5) * 0.02));
    const b = new Float64Array(K);
    const mW = W.map(() => new Float64Array(K)), vW = W.map(() => new Float64Array(K));
    const mb = new Float64Array(K), vb = new Float64Array(K);
    const b1 = 0.9, b2 = 0.999;
    for (let t = 1; t <= epocas; t++) {
      const gW = W.map(() => new Float64Array(K)), gb = new Float64Array(K);
      for (let i = 0; i < n; i++) {
        const s = Array.from({ length: K }, (_, c) => { let v = b[c]; for (let j = 0; j < k; j++) v += Z[i][j] * W[j][c]; return v; });
        const p = softmax(s);
        for (let c = 0; c < K; c++) {
          const e = (p[c] - (y[i] === c ? 1 : 0)) / n;    // ∇ = Zᵀ(P − Y)/n
          gb[c] += e;
          for (let j = 0; j < k; j++) gW[j][c] += Z[i][j] * e;
        }
      }
      const c1 = 1 - b1 ** t, c2 = 1 - b2 ** t;
      for (let j = 0; j < k; j++) for (let c = 0; c < K; c++) {
        const g = gW[j][c] + lambda * W[j][c];
        mW[j][c] = b1 * mW[j][c] + (1 - b1) * g; vW[j][c] = b2 * vW[j][c] + (1 - b2) * g * g;
        W[j][c] -= taxa * (mW[j][c] / c1) / (Math.sqrt(vW[j][c] / c2) + 1e-8);
      }
      for (let c = 0; c < K; c++) {
        mb[c] = b1 * mb[c] + (1 - b1) * gb[c]; vb[c] = b2 * vb[c] + (1 - b2) * gb[c] * gb[c];
        b[c] -= taxa * (mb[c] / c1) / (Math.sqrt(vb[c] / c2) + 1e-8);
      }
    }
    return { W, b, K };
  }

  function escores(clf, z) {
    return Array.from({ length: clf.K }, (_, c) => { let v = clf.b[c]; for (let j = 0; j < z.length; j++) v += z[j] * clf.W[j][c]; return v; });
  }

  // --------------------------------------- recorrências da interface
  class Suavizador {                    // P̂ₜ = α Pₜ + (1 − α) P̂ₜ₋₁
    constructor(alfa = 0.35) { this.alfa = alfa; this.estado = null; }
    atualizar(p) {
      this.estado = this.estado && this.estado.length === p.length
        ? p.map((v, i) => this.alfa * v + (1 - this.alfa) * this.estado[i]) : p.slice();
      return this.estado;
    }
    reiniciar() { this.estado = null; }
  }

  // Ponto médio: p₀ = 1 − r ; p += 2x + 1 (− 2y quando p ≥ 0)
  function circuloPontoMedio(cx, cy, r) {
    const pts = [];
    let x = 0, y = r, p = 1 - r;
    while (x <= y) {
      for (const [dx, dy] of [[x, y], [y, x], [-x, y], [-y, x], [x, -y], [y, -x], [-x, -y], [-y, -x]]) pts.push([cx + dx, cy + dy]);
      x++;
      if (p < 0) p += 2 * x + 1; else { y--; p += 2 * x + 1 - 2 * y; }
    }
    return pts;
  }

  // Flood fill 4-vizinhança com pilha explícita sobre ImageData
  function floodFill(imageData, sx, sy, cor) {
    const { width: w, height: h, data } = imageData, i0 = (sy * w + sx) * 4;
    const alvo = [data[i0], data[i0 + 1], data[i0 + 2]];
    if (alvo[0] === cor[0] && alvo[1] === cor[1] && alvo[2] === cor[2]) return 0;
    const pilha = [[sx, sy]];
    let pintados = 0;
    while (pilha.length) {
      const [x, y] = pilha.pop();
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const i = (y * w + x) * 4;
      if (data[i] !== alvo[0] || data[i + 1] !== alvo[1] || data[i + 2] !== alvo[2]) continue;
      data[i] = cor[0]; data[i + 1] = cor[1]; data[i + 2] = cor[2]; data[i + 3] = 255;
      pintados++;
      pilha.push([x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]);
    }
    return pintados;
  }

  return {
    LADO, nova, cinza, arredondar, integral, somaRet, T, E, R, compor, inversa, transformar, reescalar,
    equalizar, convoluir, GAUSS, gradientes, matrizRecorte, prepararFace, hogCelulas, hog, espelhar,
    carregarCascata, avaliarJanela, detectar, agrupar, ajustarPCA, projetar, softmax, treinarSoftmax,
    escores, Suavizador, circuloPontoMedio, floodFill,
    get cascata() { return cascata; },
  };
})();
