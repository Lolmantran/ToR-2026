// Section III (system model and proposed framework), required by build_paper.js.
// Kept in its own file because it is the longest section; all numbers come from
// numbers.json (results) and arch_stats.json (model_stats.py).
module.exports = function section3(h) {
  const { heading, subheading, body, figure, eq, mr, sb, sp, fr, rad, tableTitle, runs, N, ARCH, comma, f1, k,
    X, Y, Z, NV, XH, ZH, MathSum, Paragraph, Table, TableRow, TableCell, WidthType, BorderStyle, AlignmentType,
    VerticalAlign, TextRun, FONT } = h;

  // ── Table I: layer-by-layer architecture ──────────────────────────────────────
  const L = Object.fromEntries(ARCH.layers.map((l) => [l.name, l]));
  const shape = (l) => `${l.out[1]}×${l.out[2]}×${l.out[0]}`;
  const mac = (v) => (v / 1e6).toFixed(2);
  const row = (name, l, ks) => [name, ks || `${l.kernel.replace('x', '×')}, ${l.stride}`, shape(l), comma(l.params), mac(l.macs)];
  const encConv = ['enc.conv1', 'enc.conv2', 'enc.conv3', 'enc.conv4', 'enc.conv5'];
  const decConv = ['dec.tconv1', 'dec.tconv2', 'dec.tconv3', 'dec.tconv4', 'dec.tconv5'];
  const adapterParams = L['adapter.conv1'].params + L['adapter.conv2'].params;
  const adapterMacs = L['adapter.conv1'].macs + L['adapter.conv2'].macs;
  const tArch = [
    ['Layer', 'Kernel, stride', 'Output', 'Params', 'MMACs'],
    [{ t: '{i:Encoder f}{sub:θ}{i: (satellite)}', span: 5 }],
    ['Adapter (2 conv.)', '1×1, 1', '96×96×3', comma(adapterParams), mac(adapterMacs)],
    ...encConv.map((n, i) => row(`Conv ${i + 1} + PReLU`, L[n])),
    ['Power normalisation', '–', `${k} complex`, '0', '–'],
    ['{b:Encoder total}', '', '', `{b:${comma(ARCH.enc_params)}}`, `{b:${mac(ARCH.enc_macs)}}`],
    [{ t: '{i:Decoder g}{sub:φ}{i: (ground station)}', span: 5 }],
    ...decConv.map((n, i) => row(i === 4 ? 'TConv 5 + sigmoid' : `TConv ${i + 1} + PReLU`, L[n])),
    ['Mean of 3 planes', '–', '96×96×1', '0', '–'],
    ['{b:Decoder total}', '', '', `{b:${comma(ARCH.dec_params)}}`, `{b:${mac(ARCH.dec_macs)}}`],
  ];
  const B1 = { style: BorderStyle.SINGLE, size: 4, color: '000000' };
  const BORDERS = { top: B1, bottom: B1, left: B1, right: B1 };
  const W5 = [1500, 900, 1060, 820, 760];
  const archTable = new Table({
    width: { size: W5.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: W5, alignment: AlignmentType.CENTER,
    rows: tArch.map((r, ri) => new TableRow({ cantSplit: true, children: (r[0].span ? [r[0]] : r).map((c, ci) => new TableCell({
      width: { size: c.span ? W5.reduce((a, b) => a + b, 0) : W5[ci], type: WidthType.DXA }, columnSpan: c.span || 1,
      borders: BORDERS, verticalAlign: VerticalAlign.CENTER, margins: { top: 10, bottom: 10, left: 45, right: 45 },
      children: [new Paragraph({ keepNext: ri < tArch.length - 1,
        alignment: ci === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: runs(String(c.t !== undefined ? c.t : c), { size: 14, bold: ri === 0 }) })] })) })) });

  // ── Algorithm 1 ───────────────────────────────────────────────────────────────
  const T = { style: BorderStyle.SINGLE, size: 8, color: '000000' };
  const NB = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
  const algLines = [
    ['{b:Input:} training patches, labelled object images (x, y), SNR range [-10, 16] dB, K = 0.1.', 0],
    ['{b:Stage 1 (AWGN pre-training).} Train f{sub:θ}, g{sub:φ} from scratch with (8) on AWGN at 22 dB.', 0],
    ['{b:Stage 2 (fading fine-tuning).} For each batch:', 0],
    ['draw SNR{sub:i} ~ U[-10, 16] dB and h{sub:i} by (3) for every image i;', 1],
    ['z = f{sub:θ}(x), apply (2) and (4), x̂ = g{sub:φ}(ẑ); update θ, φ with (8).', 1],
    ['{b:Stage 3 (classifier).} Fine-tune c{sub:ψ} from ImageNet weights on clean x with (9).', 0],
    ['{b:Stage 4 (receiver adaptation).} Freeze θ, φ. For each batch:', 0],
    ['replace half of the images by x̂ at a random SNR and channel;', 1],
    ['update ψ with (9) on the mixed batch.', 1],
    ['{b:Output:} f{sub:θ} on the satellite; g{sub:φ} and c{sub:ψ} at the ground station.', 0],
  ];
  const algorithm = new Table({
    width: { size: 5040, type: WidthType.DXA }, columnWidths: [5040], alignment: AlignmentType.CENTER,
    rows: [
      new TableRow({ cantSplit: true, children: [new TableCell({ width: { size: 5040, type: WidthType.DXA },
        borders: { top: T, bottom: B1, left: NB, right: NB }, margins: { top: 20, bottom: 20, left: 40, right: 40 },
        children: [new Paragraph({ keepNext: true, children: runs('{b:Algorithm 1:} Training of the proposed system', { size: 16 }) })] })] }),
      new TableRow({ cantSplit: true, children: [new TableCell({ width: { size: 5040, type: WidthType.DXA },
        borders: { top: B1, bottom: T, left: NB, right: NB }, margins: { top: 30, bottom: 30, left: 40, right: 40 },
        children: algLines.map(([t, ind], i) => new Paragraph({ keepNext: i < algLines.length - 1,
          indent: { left: 200 + 240 * ind, hanging: 200 }, spacing: { after: 10 },
          children: [new TextRun({ text: `${i + 1}:  `, font: FONT, size: 16 }), ...runs(t, { size: 16 })] })) })] }),
    ] });

  const deitM = f1(ARCH.deit_params / 1e6);
  return [
    heading('III', 'System Model and Proposed Framework'),
    ...figure('fig_system.png', 'Fig. 1.', 'Proposed task-oriented satellite-to-ground system. The satellite cuts an object '
      + 'image from the observed scene and encodes it into k channel symbols; the ground station equalises, decodes and '
      + 'classifies the received image. All images, symbols and class probabilities are real outputs for a plane in a '
      + 'held-out test scene, sent over a Rician channel (K = 0.1) at 6 dB.'),
    body('Fig. 1 shows the proposed system. The satellite holds a grayscale object image {b:x} with n = 96 × 96 pixels, '
      + 'cut from a large scene around a detected or catalogued object. A Deep JSCC encoder maps it to channel symbols, the '
      + 'symbols cross the satellite-to-ground channel, and the ground station reconstructs the image and recognises the object. '
      + 'We first define the channel (Section III-A), then describe the encoder (III-B), the channel layer and decoder (III-C), '
      + 'the training procedure (III-D), the task-oriented receiver (III-E) and the complexity of each part (III-F).'),

    subheading('A', 'Satellite-to-Ground Channel'),
    body('The encoder output is normalised to unit average power,'),
    eq([mr(`${Z} = `), sb('f', 'θ'), mr(`(${X}) ∈ `), sp('ℂ', 'k'), mr(',    '), fr([mr('1')], [mr('k')]),
        sp([mr(`‖${Z}‖`)], '2'), mr(' = 1,')], 1),
    body('and is received through a block-fading channel,'),
    eq([mr(`${Y} = h${Z} + ${NV},    ${NV} ∼ 𝒞𝒩(𝟎, `), sp('σ', '2'),
        sb('𝐈', 'k'), mr('),')], 2),
    body('where SNR = 1/σ{sup:2} is the ratio of the symbol energy to the noise power, E{sub:s}/N{sub:0}. The gain h is '
      + 'constant over one image and independent between images, and follows a Rician distribution with factor K,'),
    eq([mr('h = '), rad([fr([mr('K')], [mr('K+1')])]), sp('e', 'jφ'), mr(' + '), rad([fr([mr('1')], [mr('K+1')])]),
        mr(' g,    g ∼ 𝒞𝒩(0, 1),')], 3),
    body('with φ uniform on [0, 2π) and E|h|{sup:2} = 1. As in [13] we use K = 0.1, i.e., a weak line-of-sight '
      + 'component and severe multipath. The ground station knows h, but the satellite does not, so the transmission rate cannot '
      + 'be adapted to the fade. The receiver equalises the symbols with the MMSE estimate'),
    eq([mr(`${ZH} = `), fr([sp('h', '*'), mr(Y)], [mr('|h'), sp('|', '2'), mr(' + '), sp('σ', '2')]), mr('.')], 4),

    subheading('B', 'Deep JSCC Encoder'),
    ...figure('fig_architecture.png', 'Fig. 2.', 'Architecture of the grayscale Deep JSCC transceiver (c = 4). Each layer is '
      + 'drawn as a stack of its feature maps: the sheets are real activations of the most active channels for one test image, '
      + 'their size shows the spatial resolution and the stack depth the number of channels. All kernels are 5 × 5; /2 '
      + 'and ×2 denote stride-2 down- and up-sampling. The constellations show the real transmitted and received symbols '
      + '(Rician, K = 0.1, 6 dB).'),
    body('The encoder f{sub:θ}, shown in the upper half of Fig. 2 and detailed in Table I, is fully convolutional and '
      + 'follows the design of [8] with a grayscale front end. It consists of four parts.'),
    body('{i:Input adapter.} The convolutional layers expect three input planes, so a small pixel-wise network of two 1 '
      + '× 1 convolutions (1 → 8 → 3 channels, PReLU) maps the grayscale image to three planes. It is '
      + 'initialised to copy the grey level into all three planes, so training starts from plain replication and can only '
      + `learn a better intensity mapping; it adds only ${adapterParams} parameters.`),
    body('{i:Feature extraction.} Four 5 × 5 convolutions with PReLU activations, a(u) = max(0, u) + α min(0, u) '
      + 'with a learnable slope α, follow. The first two use stride 2 and reduce the image from 96 × 96 to '
      + '48 × 48 × 16 and then 24 × 24 × 32; the next two keep the 24 × 24 resolution and '
      + 'enlarge the receptive field. After the fifth layer every output position depends on a 61 × 61-pixel '
      + 'neighbourhood of the input, so the information about an object is spread over many channel symbols, and noise on '
      + 'any single symbol damages the object only slightly.'),
    body('{i:Symbol mapping.} The fifth convolution outputs 2c planes of size 24 × 24. The first c planes are used as '
      + 'the real parts and the last c planes as the imaginary parts of a complex tensor z̃ ∈ ℂ{sup:24×24×c}, '
      + 'which is read out as a vector of'),
    eq([mr('k = '), fr([mr('H')], [mr('4')]), mr('·'), fr([mr('W')], [mr('4')]), mr('·c = 576c,    ρ = '),
        fr([mr('k')], [mr('n')]), mr(' = '), fr([mr('c')], [mr('16')])], 5),
    body(`complex symbols, where H = W = 96. With c = 4 this gives k = ${comma(k)} symbols and a bandwidth ratio of ρ = `
      + '0.25 complex symbols per pixel. The width c is the only parameter that sets the bandwidth: doubling it doubles the '
      + 'number of transmitted symbols without changing the rest of the network.'),
    body('{i:Power normalisation.} The last layer scales each image’s symbol vector to satisfy (1) exactly,'),
    eq([mr(`${Z} = `), rad([mr('k')]), fr([mr('z̃')], [mr('‖z̃‖')]), mr(',')], 6),
    body('so every transmitted image uses the same energy regardless of its content. The symbols are not quantised: they '
      + 'are sent directly as the in-phase and quadrature amplitudes of the transmitted signal. A small amount of channel noise '
      + 'therefore moves the symbols only slightly, and the reconstruction changes smoothly instead of failing, which is the '
      + 'origin of the graceful degradation of Deep JSCC [8].'),
    ...tableTitle('I', 'Layers of the Grayscale Deep JSCC (c = 4)'),
    archTable,
    new Paragraph({ spacing: { before: 30, after: 100 }, children: runs(
      'Output: height × width × channels. MMACs: millions of multiply-accumulate operations per image.',
      { size: 14, italics: true }) }),

    subheading('C', 'Channel Layer and Deep JSCC Decoder'),
    body('During training the channel (2)-(4) is inserted between encoder and decoder as a layer without trainable '
      + 'parameters: for every image a new gain h and noise vector {b:n} are drawn, and the received symbols are equalised. '
      + 'Since (2) and (4) are differentiable in {b:z}, the gradient of the reconstruction loss flows through the channel back '
      + 'to the encoder, which therefore learns symbols that the decoder can still interpret after fading and noise.'),
    body('The decoder g{sub:φ} (lower half of Fig. 2) mirrors the encoder. It first separates the real and imaginary '
      + 'parts of ẑ into 2c planes, processes them with three 5 × 5 transposed convolutions with 32 channels at '
      + '24 × 24, and restores the resolution with two stride-2 transposed convolutions to 48 × 48 × 16 '
      + 'and 96 × 96 × 3. The last layer uses a sigmoid so that pixel values lie in [0, 1]. The decoder keeps the '
      + 'three output planes of the original colour architecture, and the grayscale estimate is their average,'),
    eq([mr(`${XH} = `), fr([mr('1')], [mr('3')]), new MathSum({ children: [mr('['), sb('g', 'φ'), mr(`(${ZH})`), sb(']', 'j')],
        subScript: [mr('j=1')], superScript: [mr('3')] }), mr('.')], 7),
    body('The decoder receives neither the SNR nor the gain h, only the equalised symbols. It must therefore reconstruct '
      + 'the image from symbols whose noise level is unknown, which motivates training over a range of SNRs.'),

    subheading('D', 'Training Procedure'),
    body('The transceiver is trained end to end with the mean squared error,'),
    eq([sb('ℒ', 'JSCC'), mr(' = 𝔼 '), fr([sp([mr(`‖${X} − ${XH}‖`)], '2')], [mr('n')]), mr(',')], 8),
    body('where the expectation is over the images, the noise and the fading. Training proceeds in the stages listed in '
      + `Algorithm 1. In Stage 1 the model is trained from scratch on ${comma(N.n_patches_train)} 96 × 96 patches tiled `
      + 'from the training scenes, on AWGN at 22 dB, with Adam (learning rate 10{sup:-3} after a 5-epoch warm-up, batch 64, '
      + 'no weight decay, gradient clipping at 0.5) and a fresh random draw of 105,000 patches in every epoch. In Stage 2 it '
      + 'is fine-tuned for 25 epochs on the Rician channel, with the SNR of every image drawn uniformly from [-10, 16] dB and '
      + 'a learning rate decaying from 2·10{sup:-4} to 10{sup:-5} (cosine schedule); the checkpoint with the best mean '
      + 'validation PSNR at -6, 0, 6 and 12 dB is kept. A single model therefore serves the whole SNR range, which matters '
      + 'because the satellite does not know the channel.'),
    new Paragraph({ spacing: { after: 80 }, children: [] }),
    algorithm,
    new Paragraph({ spacing: { after: 100 }, children: [] }),

    subheading('E', 'Task-Oriented Receiver'),
    body(`The ground station classifies the reconstructed image with DeiT-Small [19] c{sub:ψ} (${deitM}M parameters), `
      + 'a vision transformer [18] pretrained on ImageNet [20]. The 96 × 96 image is copied to three channels and '
      + 'resized to 224 × 224, split into 14 × 14 patches of 16 × 16 pixels, and each patch is embedded '
      + 'as a 384-dimensional token. Together with a class token and position embeddings, the tokens pass through 12 '
      + 'transformer blocks with 6-head self-attention, so every part of the object can attend to every other part; a new '
      + 'linear layer maps the final class token to the 15 DOTA classes. Because the classes are highly imbalanced (ships '
      + 'outnumber soccer-ball fields by about 130 to 1 in our training set), we use a class-weighted cross-entropy with label '
      + 'smoothing,'),
    eq([sb('ℒ', 'cls'), mr(' = −'), sb('w', 'y'), new MathSum({ children: [sb('q', 'c'), mr(' log '), sb('p', 'c')],
        subScript: [mr('c=1')], superScript: [mr('C')] }), mr(',    '), sb('w', 'c'), mr(' ∝ '), sp([sb('N', 'c')], '−1/2'), mr(',')], 9),
    body('where p{sub:c} is the predicted probability of class c, q{sub:c} the smoothed target (smoothing factor 0.1), and '
      + 'N{sub:c} the number of training images of class c. Aerial objects have no preferred orientation, so training uses '
      + 'random 90° rotations and mirroring, together with small brightness and contrast changes. The classifier is '
      + 'trained for 8 epochs with AdamW (learning rate 3·10{sup:-4}, weight decay 0.05, batch 128, one warm-up epoch '
      + 'followed by cosine decay).'),
    body('A classifier trained on clean images sees a different input distribution after the channel. We therefore adapt only '
      + 'the receiver (Stage 4 of Algorithm 1): starting from the clean classifier, c{sub:ψ} is fine-tuned for 4 epochs '
      + '(learning rate 5·10{sup:-5}) on batches in which half of the images are replaced by their reconstructions, '
      + 'alternately from the AWGN-trained model at an SNR drawn from [0, 22] dB and from the fading-trained model at an SNR '
      + 'drawn from [-6, 22] dB, while f{sub:θ} and g{sub:φ} stay frozen. This keeps the satellite unchanged and '
      + 'can be repeated at the ground station whenever the channel conditions change.'),

    subheading('F', 'Complexity'),
    body(`Table I lists the cost of each layer. The on-board encoder has ${comma(ARCH.enc_params)} parameters and needs `
      + `${f1(ARCH.enc_macs / 1e6)} million multiply-accumulate operations (MACs) per image; on a single thread of a laptop CPU `
      + `it encodes one image in ${ARCH.enc_cpu_ms_1thread.toFixed(1)} ms. It replaces both the JPEG encoder and the channel `
      + `encoder of a digital link. At the ground station, the decoder adds ${comma(ARCH.dec_params)} parameters and `
      + `${f1(ARCH.dec_macs / 1e6)} million MACs, and the classifier ${deitM}M parameters and ${(ARCH.deit_macs / 1e9).toFixed(2)} `
      + 'billion MACs per image. The computational burden is therefore placed almost entirely on the ground, where power and '
      + 'hardware are not limited.'),
  ];
};
