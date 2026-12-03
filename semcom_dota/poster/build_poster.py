"""A1 portrait research poster on the UNSW template (yellow banner, white rounded panels with
section tabs), in the style of the EE&T poster examples.

    python poster/make_poster_figs.py    # figures at print size
    python poster/build_poster.py        ->  poster/G-D-JSCC_Poster.pptx
"""
import os, json, copy
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, 'figs')
PFIG = os.path.join(ROOT, 'paper', 'figs')
N = json.load(open(os.path.join(ROOT, 'paper', 'numbers.json')))
S = N['snr']
A = lambda ch, k, s: N['acc'][ch][k][S.index(s)]
DV = {r['scheme'].split(' (')[0].split(' [')[0]: r for r in N['data_volume']['rows']}

YELLOW, INK, NAVY = RGBColor(0xFF, 0xE6, 0x00), RGBColor(0x1F, 0x1F, 0x1F), RGBColor(0x1F, 0x2D, 0x4F)
TAB, BORDER, GREEN, RED = RGBColor(0xD6, 0xE0, 0xF5), RGBColor(0xB8, 0xC0, 0xCC), RGBColor(0x0E, 0x7C, 0x66), RGBColor(0xC0, 0x39, 0x2B)
HEAD, BODY = 'Clancy', 'Arial'          # UNSW template: Clancy headings, Arial body text

prs = Presentation(os.path.join(HERE, 'template.pptx'))
slide = prs.slides[0]
W, H = prs.slide_width / 914400, prs.slide_height / 914400
for sh in list(slide.shapes):            # keep notes and size, rebuild the canvas
    sh._element.getparent().remove(sh._element)


def box(x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None, lw=1.5, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None: s.fill.background()
    else: s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None: s.line.fill.background()
    else: s.line.color.rgb = line; s.line.width = Pt(lw)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if name: s.name = name
    return s


def text(x, y, w, h, paras, size=24, font=BODY, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None,
         space_after=6, line_spacing=1.05):
    """paras: list of str or list of (run_text, {bold, italic, color, size, font}) lists; a str starting with
    '• ' becomes a bullet."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align; para.space_after = Pt(space_after); para.line_spacing = line_spacing
        runs = [(p, {})] if isinstance(p, str) else p
        bullet = isinstance(p, str) and p.startswith('• ') or (not isinstance(p, str) and runs[0][0].startswith('• '))
        if bullet:
            pPr = para._p.get_or_add_pPr()
            pPr.set('marL', str(int(Inches(0.32)))); pPr.set('indent', str(-int(Inches(0.32))))
            from pptx.oxml.ns import qn
            bu = pPr.makeelement(qn('a:buChar'), {'char': '•'}); pPr.append(bu)
            runs = [(runs[0][0][2:], runs[0][1])] + runs[1:]
        for t, o in runs:
            r = para.add_run(); r.text = t
            f = r.font; f.name = o.get('font', font); f.size = Pt(o.get('size', size)); f.bold = o.get('bold', False)
            f.italic = o.get('italic', False); f.color.rgb = o.get('color', color)
    return tb


def panel(x, y, w, h, title, name):
    box(x, y, w, h, fill=RGBColor(0xFF, 0xFF, 0xFF), line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.035,
        lw=2.0, name=f'{name} panel')
    tw = 0.42 + 0.215 * len(title)
    box(x + 0.25, y - 0.32, tw, 0.68, fill=TAB, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2, name=f'{name} tab')
    text(x + 0.25, y - 0.32, tw, 0.68, [title], size=34, font=HEAD, color=NAVY, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, name=f'{name} title')


def pic(path, x, y, w=None, h=None, name=None):
    iw, ih = Image.open(path).size
    if w is None: w = h * iw / ih
    if h is None: h = w * ih / iw
    p = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    if name: p.name = name
    return w, h


def caption(x, y, w, t, name):
    text(x, y, w, 0.5, [[(t, {'italic': True, 'color': RGBColor(0x55, 0x55, 0x55)})]], size=17, name=name)


B = lambda t: (t, {'bold': True})
M, G = 0.6, 0.45                       # page margin, gap between side-by-side panels
V = 0.62                               # vertical gap between rows (room for the section tab)
CW = W - 2 * M
BH = 3.8                               # banner height

# ── banner ─────────────────────────────────────────────────────────────────────
box(0, 0, W, BH, fill=YELLOW, name='Banner')
box(0.55, 0.38, 2.75, 3.04, fill=RGBColor(0xFF, 0xFF, 0xFF), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06,
    name='Logo tile')
pic(os.path.join(FIG, 'unsw_logo.png'), 0.7, 0.5, w=2.45, name='UNSW logo')
text(3.7, 0.25, W - 4.2, 2.2, ['Goal-Oriented Grayscale Deep Joint Source-Channel Coding for Robust LEO '
                               'Satellite-to-Ground Object Recognition'], size=56, font=HEAD, color=INK,
     anchor=MSO_ANCHOR.MIDDLE, name='Poster title', line_spacing=0.95, space_after=0)
text(3.7, 2.5, W - 4.2, 0.62, [[B('By Nam Khanh Tran, Dr Zhitong Ni, Dr Tom Wang')]], size=30, name='Authors')
text(3.7, 3.08, W - 4.2, 0.55, ['School of Electrical Engineering and Telecommunications, UNSW Sydney'], size=26,
     name='School')

# ── row 1: background + research questions ─────────────────────────────────────
y1, h1 = BH + 0.85, 3.55
w1a = CW * 0.6; w1b = CW - w1a - G
panel(M, y1, w1a, h1, 'Background', 'Background')
text(M + 0.3, y1 + 0.5, w1a - 0.6, h1 - 0.6, [
    '• LEO satellites image the Earth at sub-metre resolution, but a ground-station pass lasts only minutes and the '
    'downlink suffers from fading.',
    '• JPEG + channel code (LDPC) loses the whole image below the code threshold: the cliff effect.',
    '• Deep joint source-channel coding (D-JSCC) degrades gracefully, but existing work sends colour images with '
    'continuous-valued symbols.',
    '• The ground station needs to know which objects are present, not every pixel: a goal-oriented task.'],
    size=21, name='Background text', space_after=5)
panel(M + w1a + G, y1, w1b, h1, 'Research Questions', 'Questions')
text(M + w1a + G + 0.3, y1 + 0.5, w1b - 0.6, h1 - 0.6, [
    [B('1. '), ('Can a lightweight grayscale D-JSCC with a 16-QAM latent recognise satellite objects reliably over a '
                'fading downlink?', {})],
    [B('2. '), ('How much data does it save against colour JPEG and colour D-JSCC?', {})],
    [B('3. '), ('How does it compare with JPEG + LDPC + 16-QAM at the same bandwidth?', {})]],
    size=21, name='Questions text', space_after=9)

# ── row 2: method ──────────────────────────────────────────────────────────────
y2 = y1 + h1 + V
aw = CW - 0.6
ah = aw * 702 / 3290
TXT = 3.0
h2 = 0.5 + TXT + ah + 0.6
panel(M, y2, CW, h2, 'Method', 'Method')
cw2 = (CW - 0.9) / 2
text(M + 0.3, y2 + 0.5, cw2, TXT, [
    [B('Dataset: '), (f'DOTA-v1.0, 1,411 aerial scenes, 15 object classes, split by scene 80/10/10 %; '
                      f'{N["n_chips"]["train"]:,} / {N["n_chips"]["val"]:,} / {N["n_chips"]["test"]:,} object '
                      'images (96 × 96, grayscale).', {})],
    [B('Encoder (satellite): '), ('grayscale adapter + 5 convolutional layers (5 × 5, PReLU) → 2,304 latent symbols, '
                                  '0.25 symbols per pixel.', {})],
    [B('Latent quantization: '), ('2 bits per real and imaginary part, so every symbol is a 16-QAM point; no channel '
                                  'code.', {})]],
    size=20, name='Method text left', space_after=7)
text(M + 0.6 + cw2, y2 + 0.5, cw2, TXT, [
    [B('Wireless channel: '), ('Rician fading, K = 0.1 (severe multipath), and AWGN (line of sight); MMSE '
                               'equaliser at the ground station.', {})],
    [B('Receiver (ground): '), ('decoder + ImageNet-pretrained DeiT-Small classifier, fine-tuned on reconstructed '
                                'images; the satellite stays unchanged.', {})],
    [B('Baselines (same bandwidth): '), ('JPEG + LDPC (IEEE 802.16e, rate 1/2) + 16-QAM, simulated at bit level, and '
                                         'JPEG + ideal capacity-achieving code.', {})]],
    size=20, name='Method text right', space_after=7)
pic(os.path.join(PFIG, 'fig_architecture_wide.png'), M + 0.3, y2 + 0.5 + TXT, w=aw, name='Architecture figure')
caption(M + 0.3, y2 + 0.5 + TXT + ah + 0.02, aw, 'Fig. 1. G-D-JSCC transceiver. Each layer is drawn as a stack of its '
        'real feature maps for one test image; the constellations are the transmitted 16-QAM and received symbols.',
        'Fig 1 caption')

# ── row 3: results ─────────────────────────────────────────────────────────────
y3 = y2 + h2 + V
lw_ = 13.6
gh = lw_ * 1920 / 4080
h3 = 0.45 + gh + 0.85
panel(M, y3, CW, h3, 'Results', 'Results')
pic(os.path.join(FIG, 'accuracy.png'), M + 0.25, y3 + 0.45, w=lw_, name='Accuracy figure')
caption(M + 0.25, y3 + 0.45 + gh + 0.02, lw_, 'Fig. 2. Recognition accuracy versus SNR at the same bandwidth '
        '(2,304 symbols per image). Failed digital links sit at 12.1 %.', 'Fig 2 caption')
rx = M + lw_ + 0.55
rw = CW - lw_ - 0.85
text(rx, y3 + 0.45, rw, 3.0, [
    [B('Severe fading (K = 0.1, 0 dB): '), (f'G-D-JSCC recognises {A("rician", "gdjscc_q2+", 0):.1f} % of the objects, '
                                            f'JPEG + LDPC + 16-QAM only {A("rician", "jpeg_ldpc*", 0):.1f} %.', {})],
    [B('Data volume: '), (f'{DV["G-D-JSCC"]["bytes"]:,.0f} bytes per object image, {DV["G-D-JSCC"]["saving"]:.1f} % less '
                          'than the original colour image, 50 % less than colour D-JSCC and 30 % less than colour '
                          'JPEG.', {})]],
    size=20, name='Key results text', space_after=8)
_, dh = pic(os.path.join(FIG, 'data_volume.png'), rx, y3 + 2.45, w=rw, name='Data volume figure')
caption(rx, y3 + 2.45 + dh, rw, 'Fig. 3. Data per object image (original colour image: 27,648 B). D-JSCC and U-Net JSCC send colour images with the same '
        '16-QAM latent.', 'Data volume caption')

# ── row 4: discussion + conclusion ─────────────────────────────────────────────
y4 = y3 + h3 + V
REF_H = 1.4
h4 = H - y4 - REF_H - 0.3
w4a = CW * 0.57
w4b = CW - w4a - G
panel(M, y4, w4a, h4, 'Discussion', 'Discussion')
dtw = w4a - 0.6 - 5.1
_, exh = pic(os.path.join(FIG, 'examples.png'), M + 0.3 + dtw + 0.2, y4 + 0.45, w=4.9, name='Examples figure')
caption(M + 0.3 + dtw + 0.2, y4 + 0.45 + exh, 4.9, 'Fig. 4. Test images over Rician fading. Ours (G-D-JSCC) blurs gradually; '
        'JPEG + LDPC images are perfect or lost (grey).', 'Fig 3 caption')
text(M + 0.3, y4 + 0.5, dtw, h4 - 0.6, [
    [B('Fading: '), ('a digital link loses the whole image in a deep fade; G-D-JSCC degrades gracefully and outperforms '
                     'even a genie-aided ideal code at every SNR.', {})],
    [B('Line of sight: '), ('from 9 dB, JPEG + LDPC is decodable and slightly ahead (at most 1.2 points); below that, '
                            f'G-D-JSCC leads ({A("awgn", "gdjscc_q2+", 6):.1f} % vs '
                            f'{A("awgn", "jpeg_ldpc*", 6):.1f} % at 6 dB).', {})],
    [B('Pixels vs task: '), ('at 0 dB on AWGN the genie-aided code has a 4.0 dB higher PSNR, yet a lower accuracy '
                             f'({A("awgn", "jpeg_ideal*", 0):.1f} % vs {A("awgn", "gdjscc_q2+", 0):.1f} %).', {})]],
    size=19, name='Discussion text', space_after=5)
panel(M + w4a + G, y4, w4b, h4, 'Conclusion', 'Conclusion')
text(M + w4a + G + 0.3, y4 + 0.5, w4b - 0.6, h4 - 0.6, [
    '• Robust object recognition over fading LEO downlinks at half the data of colour D-JSCC.',
    '• 72k-parameter encoder (43.6 M operations per image) suits on-board use.',
    f'• Adapting only the ground-station classifier adds {A("rician", "gdjscc_q2+", -12) - A("rician", "gdjscc_q2", -12):.1f} '
    'points at −12 dB, with no change to the satellite.',
    '• Next: USRP radio-link tests and object detection in full scenes.'],
    size=20, name='Conclusion text', space_after=8)

# ── references ─────────────────────────────────────────────────────────────────
yr = H - REF_H - 0.1
text(M, yr, CW, 0.45, [[('References', {'bold': True, 'font': HEAD, 'size': 24, 'color': NAVY})]],
     name='References title')
text(M, yr + 0.45, CW, REF_H - 0.45, [
    '[1] E. Bourtsoulatze, D. Burth Kurka, D. Gündüz, "Deep joint source-channel coding for wireless image '
    'transmission," IEEE TCCN, 2019.  [2] J. Liu, Q. Chen, Y. Chen, "Semantic communication for intelligent '
    'transmission and recognition of high-resolution satellite images in satellite-to-ground systems," Entropy, 2026.  '
    '[3] G.-S. Xia et al., "DOTA: A large-scale dataset for object detection in aerial images," CVPR, 2018.  '
    '[4] H. Touvron et al., "Training data-efficient image transformers & distillation through attention," ICML, '
    '2021.  [5] IEEE Std 802.16e-2005.'],
    size=14, color=RGBColor(0x44, 0x44, 0x44), name='References text')
print(f'rows: y1 {y1:.2f} y2 {y2:.2f} h2 {h2:.2f} y3 {y3:.2f} h3 {h3:.2f} y4 {y4:.2f} h4 {h4:.2f} (page {H:.2f})')

out = os.path.join(HERE, 'G-D-JSCC_Poster.pptx')
prs.save(out)
print('wrote', out)
