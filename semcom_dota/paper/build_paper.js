// IEEE conference paper (two columns, Times New Roman, US Letter), satellite scenario.
// All numbers come from numbers.json (collect_numbers.py) and the figures from figs/.
//   node paper/build_paper.js   ->  paper/Satellite_DeepJSCC_Paper.docx
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, AlignmentType, SectionType, ImageRun, Table, TableRow,
  TableCell, WidthType, BorderStyle, VerticalAlign, TabStopType, LineRuleType,
  Math: OMath, MathRun, MathFraction, MathSubScript, MathSuperScript, MathSubSuperScript, MathRadical, MathSum,
} = require('C:/nvm4w/nodejs/node_modules/docx');

const HERE = __dirname;
const N = JSON.parse(fs.readFileSync(path.join(HERE, 'numbers.json')));
const FONT = 'Times New Roman';
const COLW = 5040;                       // 3.5 in column (twips)
const S = N.snr;
const at = (arr, snr) => arr[S.indexOf(snr)];
const A = (ch, key, snr) => at(N.acc[ch][key], snr);
const P = (ch, key, snr) => at(N.psnr[ch][key], snr);
const f1 = (x) => x.toFixed(1);
const f2 = (x) => x.toFixed(2);
const comma = (x) => x.toLocaleString('en-US');

// ── text helpers ────────────────────────────────────────────────────────────────
// inline markup: {i:..} italic, {b:..} bold, {sub:..} subscript, {sup:..} superscript
function runs(text, base = {}) {
  const out = [];
  const re = /\{(i|b|sub|sup|bi|isub|isup):([^}]*)\}/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const o = { text: m[2], font: FONT, ...base };
    if (m[1] === 'i') o.italics = true;
    if (m[1] === 'b') o.bold = true;
    if (m[1] === 'bi') { o.bold = true; o.italics = true; }
    if (m[1] === 'sub') o.subScript = true;
    if (m[1] === 'sup') o.superScript = true;
    if (m[1] === 'isub') { o.subScript = true; o.italics = true; }
    if (m[1] === 'isup') { o.superScript = true; o.italics = true; }
    out.push(new TextRun(o));
    last = re.lastIndex;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}
const SP = { line: 230, lineRule: LineRuleType.AUTO };
const body = (t) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 288 },
  spacing: { after: 0, ...SP }, children: runs(t, { size: 20 }) });
const heading = (num, t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 },
  keepNext: true, children: [new TextRun({ text: `${num}. ${t}`, font: FONT, size: 20, smallCaps: true })] });
const subheading = (l, t) => new Paragraph({ spacing: { before: 100, after: 50 }, keepNext: true,
  children: [new TextRun({ text: `${l}. ${t}`, font: FONT, size: 20, italics: true })] });
const caption = (label, t) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, keepLines: true, spacing: { before: 40, after: 140 },
  children: [new TextRun({ text: `${label}  `, font: FONT, size: 16 }), ...runs(t, { size: 16 })] });
const tableTitle = (num, t) => [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 0 }, keepNext: true,
    children: [new TextRun({ text: `TABLE ${num}`, font: FONT, size: 16, smallCaps: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true,
    children: [new TextRun({ text: t, font: FONT, size: 16, smallCaps: true })] })];

function figure(file, label, cap, inches = 3.5) {
  const p = path.join(HERE, 'figs', file);
  const buf = fs.readFileSync(p);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);        // PNG header
  const W = Math.round(96 * inches);
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 100, after: 0 }, keepNext: true,
    children: [new ImageRun({ type: 'png', data: buf, transformation: { width: W, height: Math.round(W * h / w) } })] }),
    caption(label, cap)];
}


// two-column figure: placed in its own one-column continuous section by the document builder
function wideFigure(file, label, cap, inches = 7) {
  const buf = fs.readFileSync(path.join(HERE, 'figs', file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const W = Math.round(96 * inches);
  return { wide: true, items: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 0 }, keepNext: true,
    children: [new ImageRun({ type: 'png', data: buf, transformation: { width: W, height: Math.round(W * h / w) } })] }),
    caption(label, cap)] };
}

// ── equations ───────────────────────────────────────────────────────────────────
const mr = (t) => new MathRun(t);
const sb = (b, s) => new MathSubScript({ children: [mr(b)], subScript: [mr(s)] });
const sp = (b, s) => new MathSuperScript({ children: typeof b === 'string' ? [mr(b)] : b, superScript: [mr(s)] });
const fr = (n, d) => new MathFraction({ numerator: n, denominator: d });
const rad = (x) => new MathRadical({ children: x });
function eq(children, num) {
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: COLW / 2 }, { type: TabStopType.RIGHT, position: COLW }],
    spacing: { before: 60, after: 60 },
    children: [new TextRun({ text: '\t', font: FONT }), new OMath({ children }),
               new TextRun({ text: `\t(${num})`, font: FONT, size: 20 })] });
}
const X = '\u{1D431}', Y = '\u{1D432}', Z = '\u{1D433}', NV = '\u{1D427}', XH = '\u{1D431}\u0302', ZH = '\u{1D433}\u0302';

// ── tables ──────────────────────────────────────────────────────────────────────
const B1 = { style: BorderStyle.SINGLE, size: 4, color: '000000' };
const BORDERS = { top: B1, bottom: B1, left: B1, right: B1 };
function table(rows, widths, { header = 1, size = 15, align = [] } = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
    rows: rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, ci) => new TableCell({
      width: { size: widths[ci], type: WidthType.DXA }, borders: BORDERS, verticalAlign: VerticalAlign.CENTER,
      margins: { top: 15, bottom: 15, left: 50, right: 50 },
      children: [new Paragraph({ keepNext: ri < rows.length - 1, alignment: align[ci] || (ci === 0 ? AlignmentType.LEFT : AlignmentType.CENTER),
        children: runs(String(c), { size, bold: ri < header }) })] })) })) });
}

// ── content (revision after the internal GLOBECOM-style review) ───────────────────
const C = N.clean;
const nc = N.n_chips, ns = N.n_scenes;
const L = N.k;                                          // number of latent symbols per image
const DV = N.data_volume;
const dv = (name) => DV.rows.find((r) => r.scheme.startsWith(name));
const PQ = 'gdjscc_q2+';                                 // proposed: quantized latent + adapted classifier
const it = (s) => `{i:${s}}`;
const bitsQ = N.quant_bits;
const qam = 2 ** (2 * bitsQ);
const qChip = Math.round(N.uses.jpeg_ldpc_q_chip);
const BA = (ch, key, snr) => N.bacc[ch][key][S.indexOf(snr)];
const pct = (a, b) => (100 * (1 - a / b)).toFixed(0);
const best = (ch, s) => Math.max(A(ch, 'jpeg_ldpc*', s), A(ch, 'jpeg_ideal*', s));
// channel symbols per image at 16-QAM: JSCC latents 4 bits per symbol; digital data with rate-1/2 LDPC
const symJ = (bytes) => Math.round(bytes * 8 / 4);
const symD = (bytes) => Math.round(bytes * 8 * 2 / 4);
const RAWG = 96 * 96, JPEGF = 4 * 1152 / 8;              // grayscale raw bytes; JPEG frame of the LDPC baseline
const qCost = Math.max(...[['rician', [-12, -6, 0, 6, 12]], ['awgn', [-6, 0, 6, 12]]]
  .flatMap(([ch, ss]) => ss.map((s) => A(ch, 'djscc_rician+', s) - A(ch, PQ, s))));
const digAdapt = Math.max(...['rician', 'awgn'].flatMap((ch) => ['jpeg_ldpc', 'jpeg_ideal']
  .flatMap((k) => S.map((s) => A(ch, k + '+', s) - A(ch, k, s)))));
let psnrLead = S[0];                                     // last SNR up to which G-D-JSCC has the highest PSNR (fading)
for (const s of S) {
  if (P('rician', 'gdjscc_q2', s) >= Math.max(P('rician', 'jpeg_ideal', s), P('rician', 'jpeg_ldpc', s))) psnrLead = s;
  else break;
}
const losGap = Math.max(...S.filter((s) => s >= 9).map((s) =>
  Math.max(A('awgn', 'jpeg_ldpc*', s), A('awgn', 'jpeg_ideal*', s)) - A('awgn', PQ, s)));   // high-SNR AWGN gap

const titleBlock = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
    children: [new TextRun({ text: 'Goal-Oriented Grayscale Deep Joint Source-Channel Coding for Robust LEO Satellite-to-Ground Object Recognition',
      font: FONT, size: 48 })] }),
];
const AUTH = [['Nam Khanh Tran', 'University of New South Wales', 'Sydney, Australia', 'z5577208@ad.unsw.edu.au'],
              ['Zhitong Ni', 'University of New South Wales', 'Sydney, Australia', 'zhitong.ni@unsw.edu.au'],
              ['Tom Wang', 'University of New South Wales', 'Sydney, Australia', 'tom.wang@unsw.edu.au']];
const NB = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
const authorTable = new Table({
  width: { size: 10440, type: WidthType.DXA }, columnWidths: [3480, 3480, 3480], alignment: AlignmentType.CENTER,
  rows: [new TableRow({ children: AUTH.map((a) => new TableCell({
    width: { size: 3480, type: WidthType.DXA }, borders: { top: NB, bottom: NB, left: NB, right: NB },
    children: a.map((line, li) => new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: line, font: FONT, size: li === 0 ? 22 : 20, italics: li === 1 })] })) })) })] });

const R0q = A('rician', PQ, 0), Rm12q = A('rician', PQ, -12), L0 = A('rician', 'jpeg_ldpc*', 0);
const abstract = new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, ...SP }, children: [
  new TextRun({ text: 'Abstract', font: FONT, size: 18, bold: true, italics: true }),
  new TextRun({ text: '—', font: FONT, size: 18, bold: true }),
  ...runs(`Low Earth orbit (LEO) satellites acquire very-high-resolution imagery, but their bandwidth-limited and fading `
    + `downlinks can deliver only part of the collected data in time. Conventional systems compress each image and protect `
    + `the resulting bits with a channel code, which allocates bandwidth to details irrelevant to the receiver task, and their `
    + `performance degrades abruptly when the received signal-to-noise ratio (SNR) falls below the design threshold of the `
    + `code. To address these issues, we propose a goal-oriented grayscale deep joint source-channel coding (G-D-JSCC) `
    + `framework for object recognition at the ground station. A lightweight convolutional encoder on the satellite maps each `
    + `grayscale object image to quantized latent symbols that are transmitted directly as ${qam}-ary quadrature amplitude `
    + `modulation (${qam}-QAM) symbols. At the ground station, a decoder reconstructs the image and a pretrained vision `
    + `transformer, fine-tuned on reconstructed images, identifies the object without any modification of the satellite. On `
    + `the DOTA aerial dataset with 15 object classes, G-D-JSCC requires half the channel symbols of colour deep joint `
    + `source-channel coding with the same latent configuration. Over near-Rayleigh Rician fading ({i:K} = 0.1), it achieves `
    + `${f1(R0q)}% recognition accuracy at 0 dB SNR, versus ${f1(L0)}% for JPEG with fixed-rate low-density parity-check `
    + `(LDPC) coding and 16-QAM at the same bandwidth, while remaining within ${f1(losGap)} percentage points of digital `
    + `transmission under a strong line of sight at high SNR.`, { size: 18, bold: true })] });
const keywords = new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, ...SP }, children: [
  new TextRun({ text: 'Keywords', font: FONT, size: 18, bold: true, italics: true }),
  new TextRun({ text: '—', font: FONT, size: 18, bold: true }),
  new TextRun({ text: 'goal-oriented communication, deep joint source-channel coding, LEO satellite, remote sensing, latent quantization, object recognition',
    font: FONT, size: 18, bold: true, italics: true })] });

const intro = [
  heading('I', 'Introduction'),
  body(`Low Earth orbit (LEO) satellites acquire sub-metre-resolution imagery, and a single pass can generate considerably `
    + `more data than the downlink can deliver within the visibility window [1]. Since a LEO satellite is visible for only a `
    + `few minutes per pass, the contact window is a scarce resource. In time-critical applications, such as disaster `
    + `response and maritime monitoring, the ground station typically requires not every pixel but the identity of the `
    + `objects present, e.g., aircraft, ships, vehicles or damaged harbour structures. In such scenarios, the ground station `
    + `(here, a transportable terminal) often operates at a low elevation angle under multipath fading caused by terrain and `
    + `buildings, and instantaneous channel state information (CSI) is rarely available at the transmitter.`),
  body(`Conventional systems follow the separation principle [2]: the image is compressed, e.g., with the Joint `
    + `Photographic Experts Group (JPEG) standard [3], and the resulting bits are protected by a channel code, such as a `
    + `low-density parity-check (LDPC) code [4], and modulated. Separation is optimal only asymptotically, i.e., for infinite `
    + `block lengths and a channel known a priori. With short blocks on a fading channel, it exhibits the cliff effect: when `
    + `the received signal-to-noise ratio (SNR) falls below the code threshold, decoding fails and the image cannot be `
    + `recovered. Moreover, all bits are equally protected, irrespective of their relevance to the task of the receiver.`),
  body(`Goal-oriented semantic communication instead transmits only the task-relevant information [5], [6], [7]. Deep joint `
    + `source-channel coding (D-JSCC) [8] replaces the compression and channel-coding chain with an encoder and a decoder `
    + `network that are trained jointly with the wireless channel. D-JSCC has been extended with channel feedback [9], Swin `
    + `transformer backbones [10] and constellation-constrained latents that suit practical digital modulators [11], and it `
    + `has been applied to goal-oriented inference [12], [13] and to satellite image recognition [14].`),
  body(`Most D-JSCC studies, however, transmit colour images, although colour is often unnecessary for satellite recognition `
    + `tasks: panchromatic sensors deliver grayscale imagery at the highest spatial resolution, and object shape is typically `
    + `sufficient for identification. Transmitting three colour planes therefore spends bandwidth on largely redundant `
    + `information. We therefore `
    + `propose a goal-oriented grayscale D-JSCC (G-D-JSCC) framework for object recognition over the satellite-to-ground link. `
    + `Our contributions are as follows. (i) We design a lightweight G-D-JSCC encoder for grayscale satellite images whose `
    + `latent is quantized to standard quadrature amplitude modulation (QAM) symbols, building on [11], and train it over a `
    + `wide SNR range on a Rician fading channel. (ii) At the ground station, a pretrained vision transformer recognises the `
    + `object and is adapted to the reconstructed images without any modification of the satellite. (iii) On the Dataset for `
    + `Object deTection in Aerial images (DOTA) [15], we show that G-D-JSCC requires half the channel symbols of colour D-JSCC `
    + `with the same latent configuration and, at the same bandwidth, achieves higher recognition accuracy than JPEG with LDPC coding at low SNR and under `
    + `severe fading, and comparable accuracy under a strong line of sight. The novelty lies in combining a grayscale input, a QAM-constrained latent and receiver-only `
    + `adaptation for satellite object recognition, together with a channel-symbol analysis of the downlink load.`),
];

// ── Section II: system model ────────────────────────────────────────────────────
const system = [
  heading('II', 'System Model and Proposed Framework'),
  body(`Fig. 1 illustrates the proposed G-D-JSCC system. The satellite detects an object in a large scene and extracts a `
    + `grayscale object image {b:x} with ${it('N')} = ${it('H')}${it('W')} pixels; we assume an ideal class-agnostic `
    + `detector and evaluate the transmission and recognition stages. The image, rather than an on-board label, is `
    + `transmitted, because it permits human verification and the use of ground-side models that can be updated without `
    + `re-uploading weights to the satellite. The G-D-JSCC encoder maps the image to latent symbols, which are quantized and `
    + `transmitted over the wireless channel, and the ground station reconstructs the image and recognises the object. The `
    + `encoder and decoder are trained for reconstruction, whereas the task enters at the receiver; the system is thus `
    + `goal-oriented at the ground station, while the on-board encoder remains task-agnostic and reusable across tasks.`),
  ...figure('fig_system.png', 'Fig. 1.', 'Proposed goal-oriented satellite-to-ground system. The satellite encodes a detected '
    + 'object image into quantized latent symbols; the ground station reconstructs the image and identifies the object.'),
  subheading('A', 'Wireless Channel'),
  body('The encoder output is normalised to unit average power,'),
  eq([mr(`${Z} = `), sb('f', 'θ'), mr(`(${X}) ∈ `), sp('ℂ', 'L'), mr(',    '), fr([mr('1')], [mr('L')]),
      sp([mr(`‖${Z}‖`)], '2'), mr(' = 1,')], 1),
  body(`where ${it('L')} is the number of latent symbols per image. After quantization (Section II-C), the latent symbols `
    + `are transmitted over a block-fading wireless channel,`),
  eq([mr(`${Y} = h${Z}̃ + ${NV},    ${NV} ∼ 𝒞𝒩(𝟎, `), sp('σ', '2'),
      sb('𝐈', 'L'), mr('),')], 2),
  body(`where {b:z}̃ denotes the quantized latent and SNR = 1/${it('σ')}{sup:2} is the ratio of the symbol `
    + `energy to the noise power, ${it('E')}{sub:s}/${it('N')}{sub:0}. Doppler shift is assumed to be pre-compensated and `
    + `the link budget is absorbed into ${it('E')}{sub:s}/${it('N')}{sub:0}. The gain ${it('h')} is constant over one image `
    + `and independent between images, which is justified since an image occupies ${comma(L)} symbols, i.e., about 0.2 ms `
    + `at an assumed 10 Msymbol/s, well below the coherence time of a static terminal after Doppler pre-compensation. The gain follows a Rician distribution with factor ${it('K')},`),
  eq([mr('h = '), rad([fr([mr('K')], [mr('K+1')])]), sp('e', 'jφ'), mr(' + '), rad([fr([mr('1')], [mr('K+1')])]),
      mr(' g,    g ∼ 𝒞𝒩(0, 1),')], 3),
  body(`with ${it('φ')} uniform on [0, 2π) and E|${it('h')}|{sup:2} = 1. The Rician factor depends on the `
    + `elevation angle and the surroundings of the terminal: under an unobstructed view of the satellite, the line-of-sight `
    + `component dominates and ${it('K')} is large [16], whereas a transportable terminal at a low elevation angle, `
    + `surrounded by buildings or terrain, experiences severe multipath and a small ${it('K')} [14]. We therefore evaluate `
    + `near-Rayleigh fading with ${it('K')} = 0.1 and, as the limit of a dominant line of sight (${it('K')} → ∞), the `
    + `additive white Gaussian noise (AWGN) channel. CSI is available at the receiver but not at the transmitter; hence, the `
    + `transmission cannot adapt to the fade. The receiver equalises the latent symbols with the minimum mean squared error `
    + `(MMSE) estimate`),
  eq([mr(`${ZH} = `), fr([sp('h', '*'), mr(Y)], [mr('|h'), sp('|', '2'), mr(' + '), sp('σ', '2')]), mr(','), ], 4),
  body(`with ${it('h')} = 1 on the AWGN channel.`),

  subheading('B', 'G-D-JSCC Encoder'),
  ...figure('fig_architecture.png', 'Fig. 2.', 'Architecture of the G-D-JSCC transceiver. Each layer is drawn as a stack of '
    + 'its feature maps (real activations for one test image); the sheet size indicates the spatial resolution and the stack '
    + 'depth the number of feature maps. /2 and ×2 denote stride-2 down- and up-sampling.'),
  body(`The encoder ${it('f')}{sub:θ}, shown in the upper half of Fig. 2, is fully convolutional and follows the `
    + `design of [8] with a grayscale front end. It comprises four parts.`),
  body(`${it('Input adapter.')} The convolutional layers retain the three-plane input to keep the architecture identical `
    + `to colour D-JSCC; a pixel-wise network of two 1 × 1 convolutions with parametric `
    + `rectified linear unit (PReLU) activations, initialised to replicate the grey level, maps the grayscale image to three `
    + `planes.`),
  body(`${it('Feature extraction.')} A stack of convolutional layers with 5 × 5 kernels and PReLU activations follows. `
    + `The first two layers use a stride of 2 and reduce the spatial size by a factor of 4 in each dimension, while the `
    + `remaining layers use a stride of 1 to enlarge the receptive field to 61 × 61 pixels. The object information is `
    + `thus distributed over many latent symbols, and noise on any single symbol causes only minor degradation.`),
  body(`${it('Latent mapping.')} The last convolution outputs 2${it('B')} feature maps of size ${it('H')}/4 × `
    + `${it('W')}/4. The first ${it('B')} maps form the real parts and the last ${it('B')} maps the imaginary parts of the `
    + `latent, yielding`),
  eq([mr('L = '), fr([mr('HWB')], [mr('16')]), mr(',    ρ = '), fr([mr('L')], [mr('N')]), mr(' = '), fr([mr('B')], [mr('16')])], 5),
  body(`latent symbols per image, where ${it('ρ')} is the bandwidth ratio in complex symbols per pixel. The number `
    + `of feature maps ${it('B')} is the only parameter that determines the bandwidth.`),
  body(`${it('Power normalisation.')} The last layer scales the latent of each image to satisfy (1),`),
  eq([mr(`${Z} = `), rad([mr('L')]), fr([mr('z̄')], [mr('‖z̄‖')]), mr(','), ], 6),
  body(`where {b:z}̄ is the output of the last convolution.`),

  subheading('C', 'Latent Quantization and Modulation'),
  body(`The encoder output is continuous-valued, whereas a practical transmitter uses a finite constellation. Following `
    + `[11], we quantize the real and imaginary parts of every latent symbol with a uniform ${it('Q')}-bit scalar quantizer,`),
  eq([sb('z̃', 'i'), mr(' = 𝒬('), sb('z', 'i'), mr(') = Δ ( ⌊'), sb('z', 'i'), mr('/Δ⌋ + '),
      fr([mr('1')], [mr('2')]), mr(' ),')], 7),
  body(`where ${it('z')}{isub:i} is the real or imaginary part of the ${it('i')}-th latent symbol, saturated to the `
    + `2{isup:Q} levels ±Δ/2, ±3Δ/2, …, ±(2{isup:Q} − 1)Δ/2, and Δ minimises `
    + `the mean squared quantization error for a Gaussian input with the standard deviation ${it('σ')}{isub:z} of the `
    + `real and imaginary parts (Δ = 0.996${it('σ')}{isub:z} for ${it('Q')} = 2). The quantized latent of each image `
    + `is rescaled to unit average power, so that ${it('E')}{sub:s}/${it('N')}{sub:0} is defined identically for G-D-JSCC and `
    + `the digital baselines; the per-image factor (1.03 to 1.41) is not signalled, and the decoder is trained with this `
    + `rescaling in place. Each latent symbol is therefore a point of a per-image scaled square `
    + `2{sup:2}{isup:Q}-QAM constellation; hence, standard QAM symbols are transmitted without a separate channel code, and `
    + `noise robustness is provided by the learned mapping. Each image is represented by 2${it('QL')} bits. Since the `
    + `quantizer has a zero gradient almost everywhere, training employs the straight-through estimator, in which the forward `
    + `pass applies the quantizer and the backward pass treats it as the identity [17].`),
  body(`The quantized latent allows the transmitter to reuse a standard QAM modulator, with the same pilot and framing `
    + `overhead as the digital schemes, and the ground station requires no channel or source decoder for a bit stream. The `
    + `number of bits ${it('Q')} trades the precision of the latent against the constellation size.`),

  subheading('D', 'G-D-JSCC Decoder'),
  body(`The decoder ${it('g')}{sub:φ} (lower half of Fig. 2) mirrors the encoder. It separates the real and imaginary `
    + `parts of {b:z}̂ into 2${it('B')} feature maps, processes them with transposed convolutions and restores the full `
    + `resolution with two stride-2 transposed convolutions. A final sigmoid constrains the pixel values to [0, 1]. The `
    + `decoder retains the three output planes of the colour architecture, and the grayscale estimate is their average,`),
  eq([mr(`${XH} = `), fr([mr('1')], [mr('3')]), new MathSum({ children: [mr('['), sb('g', 'φ'), mr(`(${ZH})`), sb(']', 'j')],
      subScript: [mr('j=1')], superScript: [mr('3')] }), mr('.')], 8),
  body(`The decoder is given only the equalised latent, without the SNR or the gain ${it('h')}. It must therefore `
    + `reconstruct the image from latent symbols of unknown noise level, which motivates training over a range of SNRs.`),

  subheading('E', 'Training Procedure'),
  body(`During training, the quantizer and the wireless channel are inserted between the encoder and the decoder as layers `
    + `without trainable parameters: for every image, a new channel gain ${it('h')} and noise vector {b:n} are drawn, and the `
    + `received latent symbols are equalised. Since (2) and (4) are differentiable, the gradient of the reconstruction loss `
    + `propagates through the wireless channel, so that the encoder learns latent symbols that remain decodable under `
    + `fading and noise. The transceiver is trained end to end with the mean squared error,`),
  eq([sb('ℒ', 'JSCC'), mr(' = 𝔼 '), fr([sp([mr(`‖${X} − ${XH}‖`)], '2')], [mr('N')]), mr(',')], 9),
  body(`where the expectation is taken over the images, the noise and the fading. Training proceeds in the stages of `
    + `Algorithm 1, each initialised with the weights of the previous one. Drawing the SNR of every image from a wide range in `
    + `Stages 2 and 3 allows a single model to serve all channel conditions without CSI at the satellite.`),
];

// Algorithm 1
const T8 = { style: BorderStyle.SINGLE, size: 8, color: '000000' };
const algLines = [
  ['{b:Input:} training patches, labelled object images ({b:x}, {i:y}), SNR range [SNR{sub:min}, SNR{sub:max}], {i:K}.', 0],
  ['{b:Stage 1 (AWGN pre-training).} Train {i:f}{sub:θ}, {i:g}{sub:φ} from scratch with (9) on AWGN.', 0],
  ['{b:Stage 2 (fading fine-tuning).} For each batch:', 0],
  ['draw SNR{sub:i} ~ U[SNR{sub:min}, SNR{sub:max}] and {i:h}{sub:i} by (3) for every image {i:i};', 1],
  ['{b:z} = {i:f}{sub:θ}({b:x}); apply (2) and (4); update θ, φ with (9).', 1],
  ['{b:Stage 3 (quantization).} Repeat Stage 2 with (7) applied to {b:z}.', 0],
  ['{b:Stage 4 (classifier).} Fine-tune {i:c}{sub:ψ} from ImageNet weights on clean {b:x} with (10).', 0],
  ['{b:Stage 5 (receiver adaptation).} Freeze θ, φ; fine-tune {i:c}{sub:ψ} with (10) on batches in which half of the images are replaced by reconstructions of the unquantized Stage-1 and Stage-2 models at random SNRs.', 0],
  ['{b:Output:} {i:f}{sub:θ} on the satellite; {i:g}{sub:φ} and {i:c}{sub:ψ} at the ground station.', 0],
];
const algorithm = new Table({
  width: { size: 5040, type: WidthType.DXA }, columnWidths: [5040], alignment: AlignmentType.CENTER,
  rows: [
    new TableRow({ cantSplit: true, children: [new TableCell({ width: { size: 5040, type: WidthType.DXA },
      borders: { top: T8, bottom: B1, left: NB, right: NB }, margins: { top: 20, bottom: 20, left: 40, right: 40 },
      children: [new Paragraph({ keepNext: true, children: runs('{b:Algorithm 1:} Training of the proposed G-D-JSCC system', { size: 16 }) })] })] }),
    new TableRow({ cantSplit: true, children: [new TableCell({ width: { size: 5040, type: WidthType.DXA },
      borders: { top: B1, bottom: T8, left: NB, right: NB }, margins: { top: 30, bottom: 30, left: 40, right: 40 },
      children: algLines.map(([t, ind], i) => new Paragraph({ keepNext: i < algLines.length - 1,
        indent: { left: 200 + 240 * ind, hanging: 200 }, spacing: { after: 10 },
        children: [new TextRun({ text: `${i + 1}:  `, font: FONT, size: 16 }), ...runs(t, { size: 16 })] })) })] }),
  ] });

system.push(
  new Paragraph({ spacing: { after: 60 }, children: [] }), algorithm, new Paragraph({ spacing: { after: 60 }, children: [] }),
  subheading('F', 'Goal-Oriented Receiver'),
  body(`The ground station classifies the reconstructed image with ${it('c')}{sub:ψ}, a DeiT-Small data-efficient vision `
    + `transformer [18], [19] pretrained on ImageNet [20]. The image is replicated to three planes, bilinearly resized to the `
    + `classifier input and split into patch tokens, and a newly initialised linear head maps the class token to the `
    + `${it('C')} object classes. Since some classes have only a few hundred training images, we adopt a class-weighted `
    + `cross-entropy with label smoothing,`),
  eq([sb('ℒ', 'cls'), mr(' = −'), sb('w', 'y'), new MathSum({ children: [sb('q', 'c'), mr(' log '), sb('p', 'c')],
      subScript: [mr('c=1')], superScript: [mr('C')] }), mr(',    '), sb('w', 'c'), mr(' ∝ '), sp([sb('M', 'c')], '−1/2'), mr(',')], 10),
  body(`where ${it('y')} is the true class, ${it('p')}{isub:c} is the predicted probability of class ${it('c')}, `
    + `${it('q')}{isub:c} is the target smoothed with factor 0.1, ${it('w')}{isub:c} is the class weight and `
    + `${it('M')}{isub:c} is the number of training images of class ${it('c')}. Since aerial objects have no preferred `
    + `orientation, training employs random rotations by multiples of 90°, mirroring, and small brightness and contrast `
    + `changes.`),
  body(`A classifier trained on clean images suffers from a distribution shift on channel-corrupted reconstructions. We `
    + `therefore adapt only the receiver (Stage 5 of Algorithm 1): starting from the clean classifier, ${it('c')}{sub:ψ} `
    + `is fine-tuned on batches of training images, half of which are replaced by their reconstructions at random SNRs, `
    + `while the encoder and the decoder remain frozen. This procedure leaves the satellite unchanged and can be repeated at `
    + `the ground station whenever the channel conditions change.`),
);

// ── Section III: simulation results ─────────────────────────────────────────────
const tParams = [
  ['Parameter', 'Value'],
  ['Dataset', `DOTA-v1.0 training split, ${comma(ns.train + ns.val + ns.test)} scenes, 15 classes (DOTA class names)`],
  ['Scene split', `80% / 10% / 10% for training / validation / test (${comma(ns.train)} / ${ns.val} / ${ns.test} scenes)`],
  ['Object images', `${comma(nc.train)} / ${comma(nc.val)} / ${comma(nc.test)} images (training / validation / test), 96 × 96 pixels, grayscale`],
  ['G-D-JSCC', `5 × 5 kernels, 16 / 32 / 32 / 32 / 2${it('B')} filters, strides 2, 2, 1, 1, 1 (decoder mirrored); ${it('B')} = 4`],
  ['Latent', `${it('L')} = ${comma(L)} symbols (ρ = 0.25), ${it('Q')} = ${bitsQ} bits (${qam}-QAM), no channel code`],
  ['Wireless channel', `Rician block fading, ${it('K')} = 0.1; AWGN (line-of-sight limit); MMSE equalisation; one channel draw per image and SNR, shared by all schemes`],
  ['SNR', `${it('E')}{sub:s}/${it('N')}{sub:0} from -12 to 24 dB, 3 dB step`],
  ['Training', `Stage 1: 96 × 96 patches, 22 dB, Adam, learning rate 10{sup:-3}, batch 64, 115 epochs; Stage 2: 25 epochs, SNR from -10 to 16 dB, ${it('K')} = 0.1; Stage 3: 5 epochs, learning rate 10{sup:-4}`],
  ['Classifier', `DeiT-Small (16 × 16 patches, 384-dim. tokens, 12 blocks, 6 heads); AdamW, 3·10{sup:-4}, 8 epochs; adaptation: 4 epochs on unquantized reconstructions (Stage-1 model on AWGN, 0–22 dB; Stage-2 model on Rician, -6–22 dB)`],
];

const results = [
  heading('III', 'Simulation Results'),
  subheading('A', 'Dataset and Setup'),
  body(`Since the labels of the official DOTA-v1.0 test set are not public, we use its training split [15], whose `
    + `${comma(ns.train + ns.val + ns.test)} scenes contain 98,990 labelled objects in 15 classes, and divide the scenes `
    + `into 80%, 10% and 10% for training, validation and testing, yielding scene-disjoint splits; the official validation `
    + `split is reserved for future evaluation. The 5,494 objects flagged as difficult are excluded. Each object is cropped `
    + `with a 15% margin around its axis-aligned bounding box, squared by extending the shorter side, zero-padded at scene `
    + `borders, converted to grayscale and bicubically resized to 96 × 96 pixels, yielding one image per object (Fig. 3). `
    + `The median native crop is 65 pixels wide, and 68% of the objects are upsampled. The main parameters are listed in `
    + `Table I.`),
  ...figure('fig_dataset.png', 'Fig. 3.', 'DOTA labels and object images. (a) Part of one test scene with its labelled '
    + 'bounding boxes; (b) object images cropped from the boxes, one per object.', 2.9),
  ...tableTitle('I', 'Simulation Parameters'),
  table(tParams, [1250, 3790], { size: 15, align: [AlignmentType.LEFT, AlignmentType.LEFT] }),
  new Paragraph({ spacing: { after: 80 }, children: [] }),
  body(`We compare against two digital baselines that use the same bandwidth of ${it('L')} symbols per image. (i) `
    + `JPEG + LDPC + 16-QAM is the baseline of [14], simulated at the bit level: each image is JPEG-coded at the highest `
    + `quality whose entropy-coded data fit into the information bits of four codewords of the rate-1/2 LDPC code of `
    + `IEEE 802.16e [21] (on average, quality ${qChip}); the JPEG tables are assumed known at the receiver. This code length `
    + `matches the frame of one image, whereas the shortest DVB-S2 frame [22] would span almost two images. The coded bits are `
    + `interleaved and mapped to 16-QAM, which yields exactly ${it('L')} symbols. The receiver computes the bit `
    + `log-likelihood ratios, decodes each codeword by belief propagation [4], reassembles the JPEG bit stream and decodes `
    + `the image. All four codewords experience the same fade, so the digital scheme obtains no time diversity. (ii) JPEG + `
    + `genie-aided ideal code is a hypothetical capacity-achieving code that delivers ${it('L')} `
    + `log{sub:2}(1 + |${it('h')}|{sup:2}·SNR) bits without error. Since ${it('h')} is unknown at the satellite, a single `
    + `rate must be used; we select it per SNR a posteriori on the test images, which favours this scheme. An undecodable `
    + `image is replaced by a uniform mean-grey image, since the receiver must output a label for every request; it is `
    + `classified as a plane, and as planes constitute 12.1% of the test images, failed links yield 12.1% accuracy. `
    + `Recognition is measured by the accuracy on all test images, and reconstruction by the mean peak SNR (PSNR) of `
    + `${comma(N.n_patch_eval)} random 96 × 96 patches tiled from the test scenes, including lost images. With ${comma(nc.test)} test `
    + `images, the 95% confidence interval of an accuracy is about ±0.4 percentage points near 97% and ±0.7 `
    + `percentage points near 89%.`),
  subheading('B', 'Recognition of Clean Images'),
  body(`Without a wireless channel, the classifier achieves ${f2(C.acc)}% accuracy and a class-balanced accuracy, i.e., `
    + `the mean of the per-class accuracies, of ${f2(C.bacc)}%; after receiver adaptation, the clean accuracy is `
    + `${f2(C.adapted)}%. The per-class accuracy is at least ${f1(Math.min(...C.recall))}%; the rarest classes, however, `
    + `contain fewer than 20 test images. Of the ${C.n_wrong} errors, ${C.veh_conf} (${f1(100 * C.veh_conf / C.n_wrong)}%) `
    + `are confusions between small and large vehicles, which differ mainly in absolute size, a cue discarded when all objects are resized `
    + `to a common resolution.`),
];

// Table II: accuracy after transmission (ablation and baselines)
const cols = [['rician', '{i:K} = 0.1', [-12, -6, 0, 6, 12]], ['awgn', 'AWGN', [-6, 0, 6, 12]]];
const rowsII = [
  ['{b:G-D-JSCC (proposed)}', PQ],
  ['Quantized, no adapt.', 'gdjscc_q2'],
  ['Unquantized, adapted', 'djscc_rician+'],
  ['Unquantized, no adapt.', 'djscc_rician'],
  ['Stage 1 only, no adapt.', 'djscc_awgn'],
  ['JPEG + genie-aided code', 'jpeg_ideal*'],
  ['JPEG + LDPC + 16-QAM', 'jpeg_ldpc*'],
];
const t3 = [[{ t: '' }, ...cols.map(([, l, ss]) => ({ t: l, cs: ss.length }))], ['SNR (dB)', ...cols.flatMap(([, , ss]) => ss.map(String))]];
for (const [lab, key] of rowsII) {
  t3.push([lab, ...cols.flatMap(([ch, , ss]) => ss.map((s) => (key === PQ ? `{b:${f1(A(ch, key, s))}}` : f1(A(ch, key, s)))))]);
}
const W3 = [1350, ...Array(9).fill(410)];
function spanTable(rows, widths, size) {
  const total = widths.reduce((x, y) => x + y, 0);
  const cell = (c, w, bold, left, keep = true) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders: BORDERS,
    verticalAlign: VerticalAlign.CENTER, columnSpan: c.cs || 1,
    margins: { top: 15, bottom: 15, left: 30, right: 30 },
    children: [new Paragraph({ keepNext: keep, alignment: left ? AlignmentType.LEFT : AlignmentType.CENTER, children: runs(c.t, { size, bold }) })] });
  const out = [new TableRow({ cantSplit: true, children: rows[0].map((c, i) => cell(c, i === 0 ? widths[0] : widths[1] * c.cs, true)) }),
    new TableRow({ cantSplit: true, children: rows[1].map((t, i) => cell({ t }, widths[i], true)) })];
  rows.slice(2).forEach((r, ri) => out.push(new TableRow({ cantSplit: true,
    children: r.map((t, i) => cell({ t }, widths[i], false, i === 0, ri < rows.length - 3)) })));
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER, rows: out });
}

results.push(
  ...figure('fig_accuracy.png', 'Fig. 4.', `Recognition accuracy versus SNR at the same bandwidth: (a) Rician fading channel `
    + `with {i:K} = 0.1, (b) AWGN channel (line-of-sight limit). The dotted line is the accuracy of the clean classifier on `
    + `clean images (${f2(C.acc)}%); failed digital links remain at 12.1%.`),
  subheading('C', 'Recognition over the Wireless Channel'),
  ...tableTitle('II', 'Recognition Accuracy (%) after Transmission'),
  spanTable(t3, W3, 14),
  new Paragraph({ spacing: { before: 40, after: 120 }, children: runs(
    'Rows 2–4 use the Stage-3 (quantized) or Stage-2 (unquantized) model; row 5 is the unquantized Stage-1 model '
    + '(AWGN, 22 dB), evaluated on AWGN without MMSE scaling as in its training (MMSE on the Rician channel). "Adapted": '
    + 'Stage-5 classifier. Digital schemes use whichever classifier scores higher at each SNR, which favours them. '
    + 'Differences in the text are computed from unrounded values.',
    { size: 14, italics: true }) }),
  body(`Fig. 4 and Table II report the recognition accuracy after transmission. On the Rician channel with {i:K} = 0.1 `
    + `(Fig. 4(a)), G-D-JSCC achieves ${f1(Rm12q)}%, ${f1(A('rician', PQ, -6))}% and ${f1(R0q)}% accuracy at -12, -6 and `
    + `0 dB, respectively; -12 dB lies outside the training range. JPEG + LDPC + 16-QAM remains at or near the 12.1% failure floor up to 0 dB and attains only `
    + `${f1(A('rician', 'jpeg_ldpc*', 6))}% at 6 dB and ${f1(A('rician', 'jpeg_ldpc*', 12))}% at 12 dB, since deep fades `
    + `render the codewords undecodable. Even the genie-aided ideal code is inferior at every SNR `
    + `(${f1(A('rician', 'jpeg_ideal*', 0))}% at 0 dB), since without CSI at the transmitter a digital scheme must either `
    + `select a low rate or risk outage, whereas G-D-JSCC degrades gracefully.`),
  body(`With a dominant line of sight, the channel approaches AWGN (Fig. 4(b)) and deep fades become negligible. Above the `
    + `LDPC decoding threshold, JPEG + LDPC attains ${f1(A('awgn', 'jpeg_ldpc*', 9))}% from 9 dB, and the digital schemes `
    + `exceed G-D-JSCC (${f1(A('awgn', PQ, 24))}% at 24 dB) by at most ${f1(losGap)} percentage points. Below the threshold, `
    + `G-D-JSCC substantially outperforms the LDPC baseline, e.g., ${f1(A('awgn', PQ, 6))}% versus `
    + `${f1(A('awgn', 'jpeg_ldpc*', 6))}% at 6 dB and ${f1(A('awgn', PQ, -6))}% versus ${f1(A('awgn', 'jpeg_ldpc*', -6))}% at `
    + `-6 dB, where nearly all digital links fail. The genie-aided ideal code, however, is better from 6 dB onward on AWGN `
    + `(${f1(A('awgn', 'jpeg_ideal*', 6))}% at 6 dB).`),
  body(`Table II also isolates the contribution of each design choice. Quantizing the latent to ${qam}-QAM reduces the `
    + `accuracy by at most ${f1(qCost)} percentage points over the tabulated SNR range, while enabling a standard `
    + `constellation. Fine-tuning on the Rician channel over a wide SNR range raises the accuracy at 0 dB on this channel `
    + `from ${f1(A('rician', 'djscc_awgn', 0))}% (Stage-1 model) to ${f1(A('rician', 'djscc_rician', 0))}% with the same clean `
    + `classifier, at the cost of ${f1(A('awgn', 'djscc_awgn', 12) - A('awgn', 'djscc_rician', 12))} percentage points on `
    + `AWGN at 12 dB. For the proposed quantized model, receiver adaptation yields gains of `
    + `${f1(A('rician', PQ, 0) - A('rician', 'gdjscc_q2', 0))} and ${f1(A('rician', PQ, -12) - A('rician', 'gdjscc_q2', -12))} `
    + `percentage points at 0 and -12 dB, respectively, without modifying the satellite, although the adaptation used `
    + `reconstructions of the unquantized models. Applied to the digital schemes, the same classifier improves the accuracy by `
    + `at most ${f1(digAdapt)} percentage points, since their errors arise mainly from lost images; a classifier adapted to `
    + `JPEG artefacts was not evaluated.`),
  body(`At 0 dB on the Rician channel, the class-balanced accuracy is ${f1(BA('rician', 'gdjscc_q2', 0))}% for G-D-JSCC `
    + `versus ${f1(BA('rician', 'jpeg_ldpc', 0))}% for JPEG + LDPC + 16-QAM; lost digital images are always assigned to one `
    + `class, which penalises rare classes most.`),
);

results.push(
  ...figure('fig_psnr.png', 'Fig. 5.', `Mean PSNR of the reconstructed images versus SNR: (a) Rician fading channel with `
    + `{i:K} = 0.1, (b) AWGN channel (line-of-sight limit).`),
  subheading('D', 'Reconstruction Quality'),
  body(`Fig. 5 reports the PSNR of the reconstructed images. Under severe fading, G-D-JSCC achieves the highest PSNR up to `
    + `${psnrLead} dB (${f1(P('rician', 'gdjscc_q2', 0))} dB versus ${f1(P('rician', 'jpeg_ideal', 0))} dB for the `
    + `genie-aided ideal code at 0 dB). Under a strong line of sight, the digital schemes reconstruct finer detail once their `
    + `links are decodable, and the quantized latent caps the PSNR of G-D-JSCC at approximately ${f1(P('awgn', 'gdjscc_q2', 24))} dB, `
    + `versus ${f1(P('awgn', 'djscc_rician', 24))} dB for the unquantized latent at 24 dB on AWGN, where the recognition `
    + `accuracy has already saturated. Recognition accuracy, however, does not track PSNR: at 0 dB on AWGN, the genie-aided `
    + `ideal code attains a ${f1(P('awgn', 'jpeg_ideal', 0) - P('awgn', 'gdjscc_q2', 0))} dB higher PSNR than G-D-JSCC `
    + `(${f1(P('awgn', 'jpeg_ideal', 0))} dB versus ${f1(P('awgn', 'gdjscc_q2', 0))} dB on scene patches, many of which are `
    + `near-uniform), yet a lower accuracy on the object images (${f1(A('awgn', 'jpeg_ideal*', 0))}% versus ${f1(A('awgn', PQ, 0))}%). As Fig. 6 shows, G-D-JSCC `
    + `distortions appear as smooth blur that preserves object shape, whereas low-rate JPEG yields blocking artefacts or `
    + `complete loss. This supports task-based rather than fidelity-based evaluation of goal-oriented systems.`),
  ...figure('fig_examples.png', 'Fig. 6.', 'Test images over the Rician fading channel ({i:K} = 0.1): G-D-JSCC at -6, 0 '
    + 'and 6 dB and JPEG + LDPC + 16-QAM at 6 and 12 dB. Lost digital images are shown as uniform grey.', 3.0),
);

// Table III: data volume, channel symbols and on-board encoder complexity
const t4rows = [
  ['Original image', 'Colour', null, null, dv('Original').bytes, symD(dv('Original').bytes)],
  ['Original image', 'Gray', null, null, RAWG, symD(RAWG)],
  ['JPEG, quality 75', 'Colour', null, null, dv('JPEG').bytes, symD(dv('JPEG').bytes)],
  [`JPEG, quality ${qChip} (baseline)`, 'Gray', null, null, JPEGF, symD(JPEGF)],
  ['D-JSCC [8]', 'Colour', dv('D-JSCC').params, dv('D-JSCC').macs, dv('D-JSCC').bytes, symJ(dv('D-JSCC').bytes)],
  ['U-Net JSCC', 'Colour', dv('U-Net').params, dv('U-Net').macs, dv('U-Net').bytes, symJ(dv('U-Net').bytes)],
  ['G-D-JSCC (ours)', 'Gray', dv('G-D-JSCC').params, dv('G-D-JSCC').macs, dv('G-D-JSCC').bytes, symJ(dv('G-D-JSCC').bytes)],
];
const t4 = [['Scheme', 'Input', 'Encoder param.', 'Encoder MMACs', 'Bytes per image', '16-QAM symbols']];
for (const [nm, inp, pa, ma, by, sy] of t4rows) {
  const own = nm.startsWith('G-D-JSCC');
  const bb = (s) => (own ? `{b:${s}}` : s);
  t4.push([bb(nm), inp, pa ? bb(comma(pa)) : '–', ma ? bb((ma / 1e6).toFixed(1)) : '–',
    bb(comma(Math.round(by))), bb(comma(sy))]);
}
results.push(
  subheading('E', 'Data Volume and Complexity'),
  body(`Table III compares the data volume per 96 × 96 object image, the resulting number of 16-QAM channel symbols, `
    + `and the complexity of the on-board encoder. For the digital schemes, the symbols include rate-1/2 LDPC coding; for `
    + `JPEG, only the entropy-coded data are counted. The colour schemes operate on colour object images cropped identically; `
    + `D-JSCC [8] and a U-Net-style JSCC, whose encoder is the contracting path of U-Net [23], use twice as many latent `
    + `feature maps for the three colour planes, and all JSCC latents are quantized to ${qam}-QAM. G-D-JSCC requires `
    + `${comma(symJ(dv('G-D-JSCC').bytes))} symbols per image, i.e., ${pct(symJ(dv('G-D-JSCC').bytes), symJ(dv('D-JSCC').bytes))}% `
    + `fewer than colour D-JSCC with the same latent configuration per plane and `
    + `${pct(symJ(dv('G-D-JSCC').bytes), symD(dv('JPEG').bytes))}% fewer than colour JPEG at quality 75 with LDPC coding. It `
    + `uses the same number of symbols as the grayscale JPEG + LDPC baseline, so that at equal bandwidth its advantage lies in `
    + `robustness rather than data volume. Relative to the 96 × 96 raw images, its data volume is `
    + `${pct(dv('G-D-JSCC').bytes, dv('Original').bytes)}% smaller than colour and ${pct(dv('G-D-JSCC').bytes, RAWG)}% smaller `
    + `than grayscale; since most objects are upsampled, these figures refer to the common 96 × 96 representation. The `
    + `U-Net encoder requires ${(dv('U-Net').params / dv('D-JSCC').params).toFixed(1)} times as many parameters and `
    + `${(dv('U-Net').macs / dv('D-JSCC').macs).toFixed(1)} times as many operations as D-JSCC for the same number of `
    + `symbols, a significant burden on board. At the ground station, the decoder requires 43.3 MMACs and the classifier `
    + `4.24 GMACs per image.`),
  ...tableTitle('III', 'Data per Image, Channel Symbols and On-Board Encoder Complexity'),
  table(t4, [1450, 560, 830, 780, 760, 660], { size: 14 }),
  new Paragraph({ spacing: { before: 40, after: 120 }, children: runs(
    'MMACs: millions of multiply-accumulate operations per image. Symbols at 16-QAM; digital schemes include rate-1/2 '
    + 'LDPC coding.', { size: 14, italics: true }) }),
);

const conclusion = [
  heading('IV', 'Conclusion'),
  body(`We presented a goal-oriented grayscale D-JSCC framework for recognising objects in LEO satellite images at the ground `
    + `station. A lightweight grayscale encoder with a latent quantized to standard QAM symbols and a receiver-adapted `
    + `pretrained vision transformer jointly achieve ${f1(R0q)}% accuracy at 0 dB and ${f1(Rm12q)}% at -12 dB over `
    + `near-Rayleigh fading with {i:K} = 0.1, using half the channel symbols of colour D-JSCC with the same latent `
    + `configuration. At the same bandwidth, G-D-JSCC significantly outperforms a fixed-rate JPEG + LDPC + 16-QAM baseline at `
    + `low SNR and under fading, whereas under a strong line of sight at high SNR, digital transmission reconstructs finer `
    + `detail with a slightly higher recognition accuracy (by at most ${f1(losGap)} percentage points). Quantization reduces `
    + `the accuracy by at most ${f1(qCost)} percentage points.`),
  body(`This study assumes ideal detection on board, block fading with perfect CSI at the receiver, a single fading `
    + `severity, a single bandwidth ratio, a fixed-rate digital baseline without adaptive modulation and coding, a single `
    + `quantization level, upsampled object images, no colour classifier, and one training run per model. Future work will address these limitations, compare with colour D-JSCC `
    + `over the channel, and validate the scheme over a software-defined radio link.`),
];

const REFS = [
  'O. Kodheli {i:et al.}, "Satellite communications in the new space era: A survey and future challenges," {i:IEEE Commun. Surveys Tuts.}, vol. 23, no. 1, pp. 70–109, 2021.',
  'C. E. Shannon, "A mathematical theory of communication," {i:Bell Syst. Tech. J.}, vol. 27, no. 3, pp. 379–423, 1948.',
  'G. K. Wallace, "The JPEG still picture compression standard," {i:IEEE Trans. Consum. Electron.}, vol. 38, no. 1, pp. xviii–xxxiv, 1992.',
  'R. G. Gallager, "Low-density parity-check codes," {i:IRE Trans. Inf. Theory}, vol. 8, no. 1, pp. 21–28, 1962.',
  'D. Gündüz {i:et al.}, "Beyond transmitting bits: Context, semantics, and task-oriented communications," {i:IEEE J. Sel. Areas Commun.}, vol. 41, no. 1, pp. 5–41, 2023.',
  'Z. Qin, X. Tao, J. Lu, W. Tong, and G. Y. Li, "Semantic communications: Principles and challenges," arXiv:2201.01389, 2021.',
  'H. Xie, Z. Qin, G. Y. Li, and B.-H. Juang, "Deep learning enabled semantic communication systems," {i:IEEE Trans. Signal Process.}, vol. 69, pp. 2663–2675, 2021.',
  'E. Bourtsoulatze, D. Burth Kurka, and D. Gündüz, "Deep joint source-channel coding for wireless image transmission," {i:IEEE Trans. Cogn. Commun. Netw.}, vol. 5, no. 3, pp. 567–579, 2019.',
  'D. B. Kurka and D. Gündüz, "DeepJSCC-f: Deep joint source-channel coding of images with feedback," {i:IEEE J. Sel. Areas Inf. Theory}, vol. 1, no. 1, pp. 178–193, 2020.',
  'K. Yang {i:et al.}, "SwinJSCC: Taming Swin transformer for deep joint source-channel coding," {i:IEEE Trans. Cogn. Commun. Netw.}, vol. 11, no. 1, pp. 90–104, 2025.',
  'T.-Y. Tung, D. B. Kurka, M. Jankowski, and D. Gündüz, "DeepJSCC-Q: Constellation constrained deep joint source-channel coding," {i:IEEE J. Sel. Areas Inf. Theory}, vol. 3, no. 4, pp. 720–731, 2022.',
  'M. Jankowski, D. Gündüz, and K. Mikolajczyk, "Wireless image retrieval at the edge," {i:IEEE J. Sel. Areas Commun.}, vol. 39, no. 1, pp. 89–100, 2021.',
  'J. Shao, Y. Mao, and J. Zhang, "Learning task-oriented communication for edge inference: An information bottleneck approach," {i:IEEE J. Sel. Areas Commun.}, vol. 40, no. 1, pp. 197–211, 2022.',
  'J. Liu, Q. Chen, and Y. Chen, "Semantic communication for intelligent transmission and recognition of high-resolution satellite images in satellite-to-ground systems," {i:Entropy}, vol. 28, no. 7, Art. no. 803, 2026.',
  'G.-S. Xia {i:et al.}, "DOTA: A large-scale dataset for object detection in aerial images," in {i:Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2018, pp. 3974–3983.',
  '3GPP, "Study on New Radio (NR) to support non-terrestrial networks," 3rd Generation Partnership Project, Tech. Rep. TR 38.811, v15.4.0, 2020.',
  'Y. Bengio, N. Léonard, and A. Courville, "Estimating or propagating gradients through stochastic neurons for conditional computation," arXiv:1308.3432, 2013.',
  'H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. Jégou, "Training data-efficient image transformers & distillation through attention," in {i:Proc. Int. Conf. Mach. Learn. (ICML)}, 2021, pp. 10347–10357.',
  'A. Dosovitskiy {i:et al.}, "An image is worth 16x16 words: Transformers for image recognition at scale," in {i:Proc. Int. Conf. Learn. Represent. (ICLR)}, 2021.',
  'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in {i:Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2009, pp. 248–255.',
  '{i:IEEE Standard for Local and Metropolitan Area Networks, Part 16: Air Interface for Fixed and Mobile Broadband Wireless Access Systems}, IEEE Std 802.16e-2005, 2006.',
  'ETSI, "Digital Video Broadcasting (DVB); Second generation framing structure, channel coding and modulation systems for broadcasting, interactive services, news gathering and other broadband satellite applications; Part 1: DVB-S2," EN 302 307-1, V1.4.1, 2014.',
  'O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in {i:Proc. Med. Image Comput. Comput.-Assist. Interv. (MICCAI)}, 2015, pp. 234–241.',
];
const refs = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true,
    children: [new TextRun({ text: 'References', font: FONT, size: 20, smallCaps: true })] }),
  ...REFS.map((r, i) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 20 },
    indent: { left: 360, hanging: 360 }, tabStops: [{ type: TabStopType.LEFT, position: 360 }],
    children: [new TextRun({ text: `[${i + 1}]\t`, font: FONT, size: 16 }), ...runs(r, { size: 16 })] })),
];


// body as alternating two-column sections and one-column sections for wide figures
function splitSections(items) {
  const out = [], two = { page: PAGE, type: SectionType.CONTINUOUS, column: { count: 2, space: 360, equalWidth: true } };
  let cur = [];
  for (const it_ of items) {
    if (it_ && it_.wide) {
      if (cur.length) out.push({ properties: two, children: cur });
      out.push({ properties: { page: PAGE, type: SectionType.CONTINUOUS, column: { count: 1 } }, children: it_.items });
      cur = [];
    } else cur.push(it_);
  }
  if (cur.length) out.push({ properties: two, children: cur });
  return out;
}
const PAGE = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  sections: [
    { properties: { page: PAGE }, children: [...titleBlock, authorTable, new Paragraph({ spacing: { after: 200 }, children: [] })] },
    ...splitSections([abstract, keywords, ...intro, ...system, ...results, ...conclusion, ...refs]),
  ],
});
const OUT = path.join(HERE, 'Satellite_DeepJSCC_Paper.docx');
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log('Wrote', OUT); });
