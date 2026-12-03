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

