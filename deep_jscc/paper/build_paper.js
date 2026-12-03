// Build a conference-format (IEEE-style, two-column, Arial) paper skeleton.
// No em-dashes anywhere. Each section briefly introduces its concept.
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, AlignmentType, SectionType,
  ImageRun, Table, TableRow, TableCell, WidthType, ShadingType, VerticalAlign,
} = require('C:/nvm4w/nodejs/node_modules/docx');
const RES = path.join(__dirname, '..', 'results');

const PAGE = {
  size: { width: 12240, height: 15840 },            // US Letter
  margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 },
};

// ── paragraph helpers ──────────────────────────────────────────────────────────
const title = (t) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 160 },
  children: [new TextRun({ text: t, bold: true, size: 40 })],
});
const authors = (t) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 60 },
  children: [new TextRun({ text: t, size: 22 })],
});
const affil = (t) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 40 },
  children: [new TextRun({ text: t, italics: true, size: 20 })],
});
const abstractPara = (t) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 },
  children: [
    new TextRun({ text: 'Abstract—', bold: true, italics: true, size: 18 }),
    new TextRun({ text: t, italics: true, size: 18 }),
  ],
});
const indexTerms = (t) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 160 },
  children: [
    new TextRun({ text: 'Index Terms—', bold: true, italics: true, size: 18 }),
    new TextRun({ text: t, italics: true, size: 18 }),
  ],
});
const heading = (t) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100 },
  children: [new TextRun({ text: t, bold: true, size: 20 })],
});
const subheading = (t) => new Paragraph({
  spacing: { before: 120, after: 60 },
  children: [new TextRun({ text: t, italics: true, size: 20 })],
});
const body = (t) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 100 },
  children: [new TextRun({ text: t, size: 20 })],
});
const note = (t) => new Paragraph({          // editing placeholder, grey italic
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 140 },
  children: [new TextRun({ text: t, italics: true, size: 18, color: '888888' })],
});
const bullet = (t) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 60 },
  indent: { left: 200, hanging: 120 },
  children: [new TextRun({ text: '•  ' + t, size: 20 })],
});
const refItem = (t) => new Paragraph({
  spacing: { after: 40 }, indent: { left: 200, hanging: 200 },
  children: [new TextRun({ text: t, size: 18 })],
});

// ── figure / caption / table helpers ────────────────────────────────────────────
const FIGW = 300;   // px, fits a two-column IEEE column
function pngSize(p) { const b = fs.readFileSync(p); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
function figure(name) {
  const p = path.join(RES, name); const { w, h } = pngSize(p);
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 80, after: 20 },
    children: [new ImageRun({ type: 'png', data: fs.readFileSync(p),
      transformation: { width: FIGW, height: Math.round(FIGW * h / w) } })],
  });
}
const caption = (n, t) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 140 },
  children: [
    new TextRun({ text: `Fig. ${n}. `, size: 16 }),
    new TextRun({ text: t, size: 16 }),
  ],
});
const tableCaption = (n, t) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 80, after: 40 },
  children: [
    new TextRun({ text: `TABLE ${n}. `, size: 16, bold: true }),
    new TextRun({ text: t, size: 16 }),
  ],
});
function cell(text, w, header) {
  return new TableCell({
    width: { size: w, type: WidthType.DXA },
    verticalAlign: VerticalAlign.CENTER,
    shading: header ? { type: ShadingType.CLEAR, fill: 'DDDDDD', color: 'auto' } : undefined,
    children: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 20, after: 20 },
      children: [new TextRun({ text: String(text), bold: !!header, size: 16 })] })],
  });
}
function makeTable(headers, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const head = new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true)) });
  const body = rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false)) }));
  return new Table({ columnWidths: widths, width: { size: total, type: WidthType.DXA }, rows: [head, ...body] });
}

// ── front matter (single column, full width) ────────────────────────────────────
const front = [
  title('Grayscale Deep Joint Source-Channel Coding with '
      + 'Bottleneck-Adaptive Bandwidth Saving and a '
      + 'Software-Defined-Radio Proof of Concept'),
  authors('Nam Khanh Tran, Tom [Last Name], Zhitong Ni'),
  affil('[Department], [University], [City, Country]'),
  affil('Email: [nam.email], [tom.email], [zhitong.email]'),
];

// ── two-column body ─────────────────────────────────────────────────────────────
const cols = [];

cols.push(abstractPara(
  'Deep joint source-channel coding (Deep JSCC) transmits images over a noisy '
  + 'wireless channel with a single neural network and degrades gracefully instead of '
  + 'failing abruptly. We study a grayscale variant of Deep JSCC on the STL-10 dataset '
  + 'and use it to control the amount of transmitted data through the width c of the '
  + 'encoder bottleneck. Trained under a corrected recipe, the models reach 30 to 32 dB '
  + 'PSNR over a 19 dB channel across bottleneck widths from c = 8 down to c = 4, where '
  + 'c = 4 halves the transmitted data for about 2 dB of PSNR, and they match the '
  + 'quality the original Deep JSCC reports on smaller colour images at the same '
  + 'bandwidth ratios. We quantify the transmitted data in channel uses and in '
  + 'quantized bytes, compare against a JPEG plus BPSK digital baseline, and '
  + 'demonstrate the complete system as a software-defined-radio pipeline that sends an '
  + 'image as a BPSK waveform and recovers colour at the receiver. Unlike the original '
  + 'Deep JSCC paper, which evaluates only in simulation, we validate the system on '
  + 'real hardware, an Ettus USRP B210, and confirm that both the graceful degradation '
  + 'of Deep JSCC and the cliff effect of the JPEG baseline occur on an actual radio '
  + 'channel, not only in simulation.'));
cols.push(indexTerms(
  'Deep joint source-channel coding, grayscale image transmission, bandwidth '
  + 'reduction, quantization, software-defined radio, USRP, STL-10.'));

// I. Introduction
cols.push(heading('I. Introduction'));
cols.push(body(
  'Wireless image transmission is traditionally built from two separate stages: '
  + 'source coding (for example JPEG) that compresses the image into bits, and '
  + 'channel coding that protects those bits for transmission. This separation '
  + 'works well at the signal-to-noise ratio (SNR) it was designed for, but the '
  + 'quality collapses sharply once the channel becomes worse than expected, an '
  + 'effect known as the cliff effect. Deep JSCC replaces both stages with a single '
  + 'neural network that maps image pixels directly to channel symbols, and it '
  + 'degrades gracefully as the channel changes.'));
cols.push(body(
  'In this work we focus on a grayscale version of Deep JSCC and make three '
  + 'contributions: (i) a grayscale model built from the colour reference; (ii) a '
  + 'bandwidth-saving study that reduces the transmitted data by narrowing the '
  + 'encoder bottleneck; and (iii) a software-defined-radio (SDR) proof of concept '
  + 'that sends an image as a real bitstream.'));
cols.push(note(
  '[Expand: motivation for grayscale, why bandwidth matters, and an outline of the '
  + 'paper organization.]'));

// II. Background and Related Work
cols.push(heading('II. Background and Related Work'));
cols.push(body(
  'This section reviews the Deep JSCC model that our work builds on and places it '
  + 'next to classical digital transmission. We summarize the encoder-decoder '
  + 'architecture, the additive white Gaussian noise (AWGN) channel model, and the '
  + 'bandwidth ratio that measures how many channel uses are spent per source '
  + 'pixel.'));
cols.push(note(
  '[Expand: the reference Deep JSCC paper, other related JSCC works, and the JPEG '
  + 'plus digital modulation baseline used later for comparison.]'));

// III. System Model
cols.push(heading('III. System Model'));
cols.push(body(
  'We describe the end-to-end system: a convolutional encoder that maps an image to '
  + 'complex channel symbols under an average power constraint, an AWGN channel, and '
  + 'a convolutional decoder that reconstructs the image. An important clarification '
  + 'is that the network uses real-valued weights throughout; the complex channel '
  + 'symbols are formed by pairing the real outputs of the last layer into '
  + 'in-phase (I) and quadrature (Q) components.'));
cols.push(body(
  'For grayscale operation, a small learnable adapter maps the single luminance '
  + 'channel to the three-channel input that the encoder expects, so the rest of the '
  + 'network is reused without change.'));
cols.push(note(
  '[Expand: layer table, the power-normalization equation, and the exact symbol '
  + 'count k = 24 x 24 x c.]'));

// IV. Proposed Method
cols.push(heading('IV. Proposed Method'));
cols.push(body(
  'Our method keeps the reference architecture and changes only what is needed for '
  + 'grayscale operation and for controlling the amount of transmitted data.'));
cols.push(subheading('A. Grayscale Variant'));
cols.push(body(
  'Images are converted to luminance, and a learnable one-to-three-channel adapter '
  + 'is placed before the encoder. The rest of the model is unchanged, which lets us '
  + 'isolate the effect of moving from colour to grayscale.'));
cols.push(note('[Expand: adapter design and the reconstruction target.]'));
cols.push(subheading('B. Bottleneck-Adaptive Bandwidth Saving'));
cols.push(body(
  'The final encoder layer sets the number of transmitted symbols, k = 24 x 24 x c, '
  + 'where c is the bottleneck width. Reducing c lowers the transmitted data by a '
  + 'fixed fraction for every image and at every channel condition. We study c from '
  + '8 down to 4.'));
cols.push(note('[Expand: symbol counting and the data-size framing in channel uses.]'));
cols.push(subheading('C. Quantization to Bytes'));
cols.push(body(
  'To express the transmitted data in bytes and to prepare for a digital radio link, '
  + 'each symbol value is quantized to a small number of bits. We find that seven '
  + 'bits per value is near lossless.'));
cols.push(note('[Expand: scalar quantization, the clip range, and the byte metric.]'));

// V. Experimental Setup
cols.push(heading('V. Experimental Setup'));
cols.push(subheading('A. Data'));
cols.push(body(
  'We use the STL-10 dataset at 96 by 96 resolution. Colour images are converted to '
  + 'grayscale with the BT.601 luminance formula. Training uses the 105,000-image '
  + 'train-plus-unlabelled split; evaluation uses a held-out test set of 8,000 images. '
  + 'Each grayscale image is a source of n = 96 x 96 = 9,216 values.'));
cols.push(subheading('B. Data size'));
cols.push(body(
  'The encoder transmits k = 24 x 24 x c complex channel symbols per image, so the '
  + 'amount of transmitted data is set by the bottleneck width c. Relative to the RGB '
  + 'image the system ultimately delivers (27,648 values), the bandwidth ratio is '
  + 'k/n = c/48, so c = 8 gives 1/6 and c = 4 gives 1/12 (the two ratios studied in '
  + 'the reference paper). In channel uses this is 4,608 symbols (c = 8) down to 2,304 '
  + '(c = 4); at 7 bits per symbol that is 4,032 down to 2,016 bytes per image.'));
cols.push(subheading('C. Training'));
cols.push(body(
  'All models are trained from scratch with Adam at an initial learning rate of '
  + '10^-3 (with a 5-epoch linear warm-up), no weight decay, gradient '
  + 'clipping at 0.5, and a ReduceLROnPlateau schedule, using a mini-batch of 64 and '
  + 'the mean squared error loss. The AWGN channel is active during training at a '
  + 'fixed SNR_train of 19 dB, under an average power constraint P = 1. The '
  + 'five bottleneck widths are trained with this identical recipe. Reconstruction '
  + 'quality is measured by PSNR (maximum pixel value 255), averaged over the '
  + '8,000-image test set with one channel realisation per image. The numerical data '
  + 'behind every figure and table in this paper is provided as CSV files.'));

// VI. Results
cols.push(heading('VI. Results'));
cols.push(body(
  'We first reproduce and strengthen the baseline, then present the grayscale '
  + 'bottleneck sweep, the quantization analysis, and a comparison against a '
  + 'classical JPEG plus modulation baseline.'));
cols.push(subheading('A. Baseline and Training'));
cols.push(body(
  'Under the corrected training recipe, the colour reference model reaches '
  + '30.25 dB validation PSNR at 19 dB SNR, above the 28.99 dB obtained with our '
  + 'earlier training configuration. The grayscale models train stably with the same '
  + 'recipe. Fig. 1 shows the validation PSNR during training for the five grayscale '
  + 'bottleneck widths.'));
cols.push(figure('gray_training_curves.png'));
cols.push(caption(1, 'Validation PSNR during grayscale training, widths c = 8 to 4, '
  + 'identical recipe.'));

cols.push(subheading('B. Grayscale Bottleneck Sweep'));
cols.push(body(
  'Table I reports the transmitted data and reconstruction quality for bottleneck '
  + 'widths c from 8 down to 4. Reducing c lowers the number of channel uses '
  + 'k = 24 x 24 x c proportionally, from 4,608 symbols at c = 8 to 2,304 at c = 4, a '
  + '50 percent reduction. All five models stay at or above 30 dB at the 19 dB '
  + 'operating point, and quality decreases smoothly as c is reduced. Fig. 2 shows '
  + 'PSNR against channel SNR.'));
cols.push(tableCaption('I', 'Grayscale bottleneck sweep (PSNR at 19 dB SNR).'));
cols.push(makeTable(
  ['c', 'k (symbols)', 'Data saved', 'PSNR (dB)'],
  [['8', '4,608', 'ref.', '32.32'],
   ['7', '4,032', '12.5%', '31.63'],
   ['6', '3,456', '25.0%', '30.99'],
   ['5', '2,880', '37.5%', '30.63'],
   ['4', '2,304', '50.0%', '30.16']],
  [800, 1400, 1200, 1400]));
cols.push(figure('gray_psnr_vs_snr.png'));
cols.push(caption(2, 'Grayscale PSNR versus channel SNR for c = 8 to 4. Wider c gives '
  + 'higher PSNR; all curves degrade gracefully.'));
cols.push(body(
  'Fig. 3 shows example reconstructions at the 19 dB operating point. Even at c = 4, '
  + 'which transmits half the data of the c = 8 baseline, the images are visually '
  + 'close to the originals; the loss appears as mild smoothing rather than visible '
  + 'artefacts.'));
cols.push(figure('qualitative_grayscale.png'));
cols.push(caption(3, 'Example grayscale reconstructions at SNR 19 dB for bottleneck '
  + 'widths c = 8, 6, 4 (channel uses reduced by 0, 25, 50 percent).'));

cols.push(subheading('C. Quantization Analysis'));
cols.push(body(
  'To send the symbols as bits, each symbol value is quantized with N bits over the '
  + 'range that covers the symbol distribution. Table II reports the effect on the '
  + 'chosen c = 4 model. Seven bits per symbol is near lossless, costing only 0.03 dB, '
  + 'and gives a data-transfer footprint of k x 7 / 8 = 2,016 bytes per image. Below '
  + 'five bits the quality falls quickly. Fig. 4 shows the same trend.'));
cols.push(tableCaption('II', 'Quantization of the c = 4 model (channel at 19 dB SNR).'));
cols.push(makeTable(
  ['Bits', 'Bytes', 'PSNR (dB)', 'Loss (dB)'],
  [['8', '2,304', '30.15', '0.01'],
   ['7', '2,016', '30.13', '0.03'],
   ['6', '1,728', '30.04', '0.12'],
   ['5', '1,440', '29.71', '0.45'],
   ['4', '1,152', '28.49', '1.67'],
   ['3', '864', '24.88', '5.28']],
  [900, 1300, 1300, 1300]));
cols.push(figure('gray_quant_bits.png'));
cols.push(caption(4, 'Reconstruction PSNR of the c = 4 model versus bits per symbol. '
  + 'Quality is flat down to seven bits.'));

cols.push(subheading('D. Comparison with a Digital Baseline'));
cols.push(body(
  'We compare grayscale Deep JSCC against a digital baseline of JPEG at quality 73 '
  + 'followed by uncoded BPSK over the same AWGN channel. Fig. 5 shows the result. '
  + 'The digital baseline shows a sharp cliff: it fails completely below about 10 dB '
  + 'and reaches roughly 33 dB above 13 dB. Deep JSCC degrades gracefully and stays '
  + 'usable across the whole range. At 19 dB the digital baseline is slightly higher '
  + 'in PSNR, but the c = 4 model transmits fewer bytes (2,016) than the average JPEG '
  + 'file (about 2,317 bytes) while avoiding the cliff.'));
cols.push(figure('gray_vs_jpeg.png'));
cols.push(caption(5, 'Grayscale Deep JSCC versus JPEG plus BPSK over AWGN. The digital '
  + 'baseline fails below its cliff; Deep JSCC does not.'));

cols.push(subheading('E. Comparison with the Original Deep JSCC'));
cols.push(body(
  'Table III compares this work with the original Deep JSCC paper. Both use the same '
  + 'encoder-decoder architecture, the same AWGN channel, the same PSNR metric, and '
  + 'the same bandwidth ratios (1/6 and 1/12). The main differences are the dataset '
  + '(we use the nine-times-larger STL-10 images instead of CIFAR-10) and grayscale '
  + 'operation.'));
cols.push(tableCaption('III',
  'This work versus the original Deep JSCC (Bourtsoulatze et al., 2019).'));
cols.push(makeTable(
  ['Aspect', 'Original [1]', 'This work'],
  [['Dataset', 'CIFAR-10, 32x32 RGB', 'STL-10, 96x96 gray'],
   ['Source values/image', '3,072', '9,216'],
   ['Channel', 'AWGN, Rayleigh', 'AWGN'],
   ['k/n ratios', '1/6, 1/12', '1/6 to 1/12'],
   ['SNR_train', '1 to 19 dB', '19 dB'],
   ['PSNR @ 1/6, 19 dB', '~33 (colour)', '32.32 (gray)'],
   ['PSNR @ 1/12, 19 dB', '~30 (colour)', '30.16 (gray)']],
  [1650, 1650, 1500]));
cols.push(body(
  'At the same bandwidth ratio and SNR, our grayscale models reach 32.32 dB '
  + '(k/n = 1/6) and 30.16 dB (k/n = 1/12), close to the roughly 33 dB and 30 dB the '
  + 'original reports on CIFAR-10 (read from Fig. 4 of [1]), even though STL-10 images '
  + 'are nine times larger. The reason is that a grayscale source has one third of the '
  + 'values of a colour source, so the same number of channel symbols carries it more '
  + 'comfortably. Our colour STL-10 baseline (30.25 dB at k/n = 1/6) is lower, as '
  + 'expected for larger colour images. Both systems show the same graceful '
  + 'degradation with no cliff effect. Beyond reproducing the method, this work adds '
  + 'the grayscale variant, the bottleneck data-size study, and the SDR plus colour '
  + 'recovery demonstration, none of which appear in the original.'));

// VII. SDR Demonstration
cols.push(heading('VII. Software-Defined-Radio Demonstration'));
cols.push(body(
  'We implement the transmitter and receiver as two functions: one maps an image to '
  + 'a bitstream (encoder, quantization, bit packing), and the other maps a bitstream '
  + 'back to an image. Bits cannot be placed on the antenna directly; they are first '
  + 'mapped to BPSK symbols and then shaped into a smooth waveform by a raised-cosine '
  + 'filter before the radio transmits them. The receiver synchronises to the frame, '
  + 'samples at the symbol instants, demodulates back to bits, and reconstructs the '
  + 'image. Fig. 6 shows the full pipeline.'));
cols.push(figure('sdr_pipeline.png'));
cols.push(caption(6, 'Full Deep JSCC over USRP pipeline. Green and purple blocks are '
  + 'built and tested in software; the blue USRP steps run on the radio hardware.'));
cols.push(body(
  'Because the transmitted image is grayscale, the final receiver step recovers '
  + 'colour for display using a pretrained colorization network. The colours are '
  + 'predicted from the grayscale content, so the output looks like a natural colour '
  + 'photo but does not match the original colours exactly; we therefore treat this as '
  + 'display colorization rather than true colour recovery. Fig. 7 shows examples.'));
cols.push(figure('colour_recovery.png'));
cols.push(caption(7, 'Colour recovery at the receiver: original colour, received '
  + 'grayscale, and the colorized output (predicted colour).'));
cols.push(body(
  'Fig. 8 shows an image to bits to image round trip through the software pipeline. '
  + 'At 19 dB SNR the grayscale reconstruction is about 30 dB, matching the c = 4 '
  + 'model, and the picture is visually close to the original. The transmit and '
  + 'receive chains, including BPSK modulation, raised-cosine pulse shaping, and frame '
  + 'synchronization, are implemented and verified in simulation, and then confirmed on '
  + 'real hardware in the next subsection.'));
cols.push(figure('sdr_roundtrip.png'));
cols.push(caption(8, 'Round trip through the software pipeline: input, decoded at '
  + '19 dB SNR, and decoded over a clean link.'));

cols.push(subheading('D. Real Hardware Validation on a USRP B210'));
cols.push(body(
  'The pipeline above is not only simulated: we run it over the air on an Ettus '
  + 'Research USRP B210, a two-channel software-defined radio, in a cabled loopback '
  + 'configuration (a fixed attenuator between the TX/RX and RX2 ports of the same RF '
  + 'front end, so results are reproducible and safe to run repeatedly). The device is '
  + 'controlled through the UHD Python API at a 1 MS/s sample rate and a 2.4 GHz '
  + 'carrier. For each trial the transmitter and receiver run as two threads of one '
  + 'process, since a USRP cannot be shared across processes; the frame is repeated '
  + 'with guard silence while the receiver captures continuously, and a cross-'
  + 'correlation against the known preamble locates and phase-aligns the frame before '
  + 'demodulation. This is, to our knowledge, the first time Deep JSCC has been '
  + 'evaluated on real radio hardware rather than in simulation alone.'));
cols.push(body(
  'Fig. 9 sweeps the USRP transmit gain, which sets the real link SNR, across all '
  + 'ten test images (one per STL-10 class), sending each over the identical '
  + 'physical link and frame format so only the codec differs (Table IV). We call '
  + 'a decode "usable" at 25 dB PSNR or above, a threshold well below where images '
  + 'look degraded to the eye. Deep JSCC is usable in 9 of 10 images already at '
  + '10 dB gain and in 10 of 10 from 15 dB up, holding a stable mean of about '
  + '30 to 32 dB regardless of how much further the gain is raised. JPEG needs '
  + 'much more gain before it is usable at all: 0 of 10 at 10 to 15 dB, rising to '
  + '2 of 10 at 20 dB, 5 of 10 at 25 dB, and 6 of 10 at 30 dB, our highest gain '
  + 'tested. In every one of the 50 JPEG trials across this sweep, the bit error '
  + 'rate never exceeded 0.53%, meaning the bitstream was at least 99.47% correct, '
  + 'yet 34 of those 50 trials produced no usable image, because a handful of '
  + 'flipped bits desynchronizes JPEG’s variable-length entropy code. One further '
  + 'nuance: at the lowest gain tested, Deep JSCC itself is pushed close to and '
  + 'below its training SNR of 19 dB, and one of the ten images (a plane) '
  + 'collapsed to 6.77 dB PSNR, so graceful degradation holds reliably within the '
  + 'model’s operating range rather than unconditionally.'));
cols.push(figure('usrp_gain_sweep.png'));
cols.push(caption(9, 'Real USRP B210 measurement across 10 images (one per STL-10 '
  + 'class): PSNR of usable decodes versus TX gain, with the usable count out of '
  + '10 annotated at each point, Deep JSCC vs JPEG plus BPSK.'));
cols.push(tableCaption('IV', 'Real USRP hardware, gain sweep, n = 10 images per point.'));
cols.push(makeTable(
  ['TX gain (dB)', 'JSCC mean PSNR', 'JSCC usable', 'JPEG mean PSNR', 'JPEG usable'],
  [['10', '29.3 dB (std 7.9)', '9/10', 'n/a', '0/10'],
   ['15', '31.8 dB (std 2.3)', '10/10', 'n/a', '0/10'],
   ['20', '32.0 dB (std 2.6)', '10/10', '33.6 dB', '2/10'],
   ['25', '32.0 dB (std 2.6)', '10/10', '33.8 dB', '5/10'],
   ['30', '32.0 dB (std 2.6)', '10/10', '33.5 dB', '6/10']],
  [1300, 1500, 900, 1400, 900]));
cols.push(body(
  'We also repeat the bottleneck-width sweep of Section VI-B on real hardware at a '
  + 'fixed 20 dB gain (Fig. 10, Table V). Four of the five widths match the '
  + 'same-image simulation PSNR to within 0.01 dB; the exception, c = 7, differs by '
  + '0.58 dB because that particular real trial had a small number of genuine bit '
  + 'errors (10 out of 56,448 bits) rather than any discrepancy in the pipeline '
  + 'itself. This is strong evidence that the simulation results in Section VI '
  + 'transfer to a real radio channel.'));
cols.push(figure('usrp_bottleneck_hardware.png'));
cols.push(caption(10, 'Bottleneck-width sweep (c = 8 to 4) on real USRP hardware '
  + 'against the same-image simulation reference.'));
cols.push(tableCaption('V', 'Bottleneck sweep, real hardware vs. simulation (20 dB gain).'));
cols.push(makeTable(
  ['c', 'BER', 'HW PSNR', 'Sim. PSNR (same image)'],
  [['8', '0.000016', '33.28 dB', '33.27 dB'],
   ['7', '0.000177', '32.14 dB', '32.72 dB'],
   ['6', '0.000021', '31.83 dB', '31.83 dB'],
   ['5', '0.000000', '31.88 dB', '31.88 dB'],
   ['4', '0.000000', '31.29 dB', '31.29 dB']],
  [800, 1200, 1200, 1900]));
cols.push(body(
  'Finally, Fig. 11 shows a qualitative example at 20 dB gain: even where JPEG '
  + 'technically decodes rather than failing outright, a single bit error out of '
  + '16,600 (0.006%) is enough to corrupt entire 8x8 blocks of the image, dropping it '
  + 'to 12.40 dB, visibly worse than a total loss would suggest from the PSNR number '
  + 'alone. Deep JSCC recovers the same image with zero bit errors and no visible '
  + 'artefacts. Table VI illustrates this qualitatively on four representative images '
  + 'at 20 dB and 25 dB, consistent with the aggregate statistic in Table IV: at '
  + '20 dB, three of these four failed or were badly corrupted while Deep JSCC held '
  + 'up on all four; by 25 dB most JPEG runs, including these, cross the threshold '
  + 'and decode cleanly.'));
cols.push(new Paragraph({ pageBreakBefore: true, children: [] }));   // Fig 11 + Table VI kept off the previous page: back-to-back tables there caused a column-balancing overlap
cols.push(figure('usrp_qualitative.png'));
cols.push(caption(11, 'Real USRP reception at 20 dB gain: original, Deep JSCC '
  + '(0 bit errors), and JPEG (1 bit error, visibly corrupted).'));
cols.push(tableCaption('VI', 'Real hardware, four representative images, before and after JPEG’s threshold.'));
cols.push(makeTable(
  ['Image', 'JSCC PSNR', 'JPEG @ 20 dB', 'JPEG @ 25 dB'],
  [['plane', '31.29 dB', 'image lost', '33.59 dB'],
   ['plane_b', '36.52 dB', 'image lost', 'not tested'],
   ['boat', '32.20 dB', '12.40 dB', '34.37 dB'],
   ['cat', '28.86 dB', 'image lost', '33.80 dB']],
  [1300, 1200, 1300, 1300]));

// VIII. Discussion and Limitations
cols.push(heading('VIII. Discussion and Limitations'));
cols.push(body(
  'The results show a smooth trade-off between transmitted data and reconstruction '
  + 'quality: each reduction in the bottleneck width c removes a fixed fraction of the '
  + 'channel symbols for a small, predictable PSNR cost. A few points need care when '
  + 'reading the numbers.'));
cols.push(bullet(
  'Grayscale and colour PSNR are not directly comparable: a grayscale image is a '
  + 'lower-dimensional, easier target, so its higher PSNR does not mean the grayscale '
  + 'model is a better colour codec.'));
cols.push(bullet(
  'The colour images at the receiver are produced by a pretrained colorizer. The '
  + 'colours are predicted from grayscale, so this is display colorization, not true '
  + 'colour recovery, and colour PSNR against the original is inherently limited.'));
cols.push(bullet(
  'The USRP trials use a cabled loopback with a fixed attenuator, not an open-air '
  + 'link with multipath and mobility; the transmit gain sweep stands in for varying '
  + 'channel quality. An antenna-based, longer-range trial is the natural next step.'));
cols.push(bullet(
  'With the digital BPSK link, quality is high while bit errors are rare and then '
  + 'drops sharply once errors appear (a cliff, confirmed on real hardware in Section '
  + 'VII-D); this differs from the graceful analog-JSCC degradation and is a property '
  + 'of carrying the source code as bits rather than analog symbols.'));
cols.push(bullet(
  'Deep JSCC’s graceful degradation holds within its trained operating range, not '
  + 'unconditionally: at 10 dB TX gain, well below the 19 dB training SNR, 9 of 10 '
  + 'real hardware trials stayed usable but one collapsed to 6.77 dB PSNR (Table IV). '
  + 'The claim is that Deep JSCC avoids JPEG’s brittle all-or-nothing failure near and '
  + 'above its design point and fails less often than JPEG even well below it, not '
  + 'that it is immune to arbitrarily poor channels.'));

// IX. Conclusion and Future Work
cols.push(heading('IX. Conclusion and Future Work'));
cols.push(body(
  'We presented a grayscale variant of deep joint source-channel coding and used it '
  + 'to study how much transmitted data can be saved by narrowing the encoder '
  + 'bottleneck. On STL-10 the grayscale models reach about 30 to 32 dB at the 19 dB '
  + 'operating point across bottleneck widths from c = 8 down to c = 4, halving the '
  + 'transmitted data at the smallest width, and matching the quality the original '
  + 'method reports on smaller colour images at the same bandwidth ratios. We also '
  + 'demonstrated the system as a software-defined-radio pipeline that sends an image '
  + 'as a bitstream and recovers colour at the receiver, and, unlike the original '
  + 'Deep JSCC paper, validated it on real USRP B210 hardware across ten images, one '
  + 'per STL-10 class: Deep JSCC produced a usable image (PSNR >= 25 dB) in 9 to 10 '
  + 'of 10 trials at every gain tested, while a JPEG plus BPSK baseline needed '
  + 'substantially more transmit power to reach even a 60% success rate at our '
  + 'highest gain, confirming in a real radio channel the graceful-degradation '
  + 'property that motivates this line of work. '
  + 'An open-air, antenna-based trial with mobility and multipath is the main '
  + 'direction for future work, together with joint training of the colour-recovery '
  + 'step and an extension to QPSK signalling.'));

// References
cols.push(heading('References'));
cols.push(refItem(
  '[1] E. Bourtsoulatze, D. Burth Kurka, and D. Gunduz, "Deep Joint Source-Channel '
  + 'Coding for Wireless Image Transmission," IEEE Transactions on Cognitive '
  + 'Communications and Networking, 2019.'));
cols.push(refItem('[2] [Add references as needed.]'));

// ── assemble ────────────────────────────────────────────────────────────────────
const doc = new Document({
  styles: { default: { document: { run: { font: 'Times New Roman', size: 20 } } } },
  sections: [
    { properties: { page: PAGE }, children: front },
    {
      properties: {
        type: SectionType.CONTINUOUS,
        page: PAGE,
        column: { count: 2, space: 480 },
      },
      children: cols,
    },
  ],
});

const out = path.join(__dirname, 'TOR_Paper_Draft.docx');
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(out, buf);
  console.log('Wrote', out);
});
