"""Generate 'pdf result/USRP_Setup_Guide.pdf' - a practical step-by-step guide for
running the Deep-JSCC SDR loopback demo once the USRP hardware arrives.
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image as RLImage, HRFlowable)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
OUT_DIR = os.path.join(HERE, 'pdf result')
os.makedirs(OUT_DIR, exist_ok=True)

C_DARK = colors.HexColor('#2C3E50'); C_TEAL = colors.HexColor('#16A085')
C_LIGHT = colors.HexColor('#ECF0F1'); C_WHITE = colors.white
C_CODE = colors.HexColor('#1B2631'); C_WARNBG = colors.HexColor('#FFF3CD')

styles = getSampleStyleSheet()
def st(n, b='Normal', **k): return ParagraphStyle(n, parent=styles[b], **k)
S_TITLE = st('T', 'Title', fontSize=19, textColor=C_DARK, alignment=TA_CENTER, spaceAfter=4)
S_SUB = st('S', fontSize=12, textColor=C_TEAL, alignment=TA_CENTER, spaceAfter=4)
S_META = st('M', fontSize=9.5, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=3)
S_BODY = st('B', fontSize=10, textColor=colors.HexColor('#2C2C2C'), leading=15,
            spaceAfter=6, alignment=TA_JUSTIFY)
S_BUL = st('BL', fontSize=10, textColor=colors.HexColor('#2C2C2C'), leading=15,
           leftIndent=14, spaceAfter=3)
S_CODE = st('CO', 'Code', fontSize=8.8, textColor=C_WHITE, leading=13)
S_CAP = st('CAP', fontSize=8.5, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=9)
S_WARN = st('W', fontSize=9.5, textColor=colors.HexColor('#7A4A00'), leading=14,
            spaceAfter=6, alignment=TA_JUSTIFY, backColor=C_WARNBG, borderPad=8,
            leftIndent=4, rightIndent=4)

def body(t): return Paragraph(t, S_BODY)
def bullet(t): return Paragraph(f'&#8226;&nbsp; {t}', S_BUL)
def cap(t): return Paragraph(f'<i>{t}</i>', S_CAP)
def warn(t): return Paragraph(t, S_WARN)
def sp(n=6): return Spacer(1, n)
def box(title, color=C_TEAL):
    tb = Table([[Paragraph(f'<b>{title}</b>', st('BX', fontSize=11, textColor=C_WHITE))]],
               colWidths=[16.4 * cm])
    tb.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), color),
        ('LEFTPADDING', (0, 0), (-1, -1), 10), ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5)])); return tb
def code(lines):
    p = [Paragraph(l, S_CODE) for l in lines]
    tb = Table([[p]], colWidths=[16.4 * cm])
    tb.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), C_CODE),
        ('LEFTPADDING', (0, 0), (-1, -1), 12), ('RIGHTPADDING', (0, 0), (-1, -1), 12),
        ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 8)]))
    return tb
def dtable(header, rows, widths):
    data = [[Paragraph(f'<b>{h}</b>', S_BODY) for h in header]]
    for r in rows:
        data.append([Paragraph(str(v), S_BODY) for v in r])
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), C_TEAL),
        ('TEXTCOLOR', (0, 0), (-1, 0), C_WHITE),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [C_LIGHT, C_WHITE]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CCCCCC')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]))
    return t
def fig(name, width=13.0 * cm):
    from PIL import Image as PILImage
    p = os.path.join(RES, name); w, h = PILImage.open(p).size
    return RLImage(p, width=width, height=width * h / w)

story = [
    Paragraph('Deep-JSCC SDR Demo &#8212; USRP Setup Guide', S_TITLE),
    Paragraph('How to run the image-over-radio demo when the USRP arrives', S_SUB),
    sp(3),
    Paragraph('Author: Nam Khanh Tran&nbsp;&nbsp;|&nbsp;&nbsp;July 2026', S_META),
    sp(3), HRFlowable(width='100%', thickness=1.5, color=C_TEAL), sp(8),
]
story.append(body(
    'This guide takes you from an unopened USRP to a working over-the-air image '
    'transmission using the Deep-JSCC pipeline. The software is already written and '
    'tested in simulation; the steps below add the real radio. Follow them in order: '
    'each stage checks that the previous one worked before adding risk.'))

# 0. What you need
story.append(box('0.  What you need'))
story.append(sp(6))
story.append(bullet('A USRP (for example B200 / B210 / N210) and its USB 3.0 or '
                    'Ethernet cable.'))
story.append(bullet('Two antennas for the chosen band, or one SMA cable plus an '
                    'attenuator (20-30 dB) for the safer cabled test.'))
story.append(bullet('The project code (this repository) and its Python environment.'))
story.append(bullet('The UHD driver and its Python API (installed in Step 1).'))

# 1. Install UHD
story.append(box('1.  Install the UHD driver and Python API'))
story.append(sp(6))
story.append(body('UHD is the driver that talks to the USRP. The easiest cross-platform '
                  'way is conda-forge, which installs the library and the Python bindings '
                  'together:'))
story.append(code(['conda install -c conda-forge uhd']))
story.append(body('Alternatively, on Windows you can use the Ettus binary installer from '
                  'files.ettus.com, then make sure its Python bindings are on your '
                  'PYTHONPATH. After installing, download the FPGA images once:'))
story.append(code(['uhd_images_downloader']))

# 2. Detect the device
story.append(box('2.  Plug in and detect the USRP'))
story.append(sp(6))
story.append(body('Connect the USRP and confirm the computer sees it:'))
story.append(code(['uhd_find_devices', '# then, for full details:', 'uhd_usrp_probe']))
story.append(body('You should see your device listed (serial number, type). Also check '
                  'the Python API imports inside the project environment:'))
story.append(code(['python -c "import uhd; print(uhd.__version__)"']))
story.append(warn('<b>If nothing is found:</b> use a USB 3.0 port (blue) and a good '
                  'cable, re-run uhd_images_downloader, and on Windows check the USRP '
                  'appears in Device Manager. Do not continue until the device is '
                  'detected.'))

# 3. Cabled loopback
story.append(box('3.  First test: cabled loopback (safest)'))
story.append(sp(6))
story.append(body('Before transmitting over the air, connect the USRP TX port to the RX '
                  'port with an SMA cable and an attenuator (20-30 dB) to protect the '
                  'receiver. This tests the whole chain with no antennas:'))
story.append(code([
    'cd deep_jscc',
    'python sdr/usrp_loopback.py --mode hardware \\',
    '&nbsp;&nbsp;--freq 915e6 --rate 1e6 --txgain 30 --rxgain 30']))
story.append(body('A successful run prints the frame location, the bit error rate (BER), '
                  'and the PSNR, and saves the reconstructed image to '
                  'results/usrp_hardware_out.png. At a clean link you should see BER '
                  'near 0 and PSNR around 31 dB (matching the simulation).'))
story.append(warn('<b>Tip:</b> start with the TX gain low and raise it until the BER '
                  'drops to zero. Too much gain saturates the receiver and increases '
                  'errors.'))

# 4. Over the air
story.append(box('4.  Over-the-air transmission'))
story.append(sp(6))
story.append(body('Remove the cable, attach antennas to TX and RX, and run the same '
                  'command. Keep the two antennas a short distance apart:'))
story.append(code([
    'python sdr/usrp_loopback.py --mode hardware \\',
    '&nbsp;&nbsp;--freq 915e6 --rate 1e6 --txgain 40 --rxgain 40 --colorize']))
story.append(body('The receiver correlates against a known preamble to find the frame, '
                  'corrects a constant phase, and decodes. Add --colorize to recover a '
                  'colour image at the end. If the BER is high, raise the gains a little '
                  'or move the antennas closer; if it stays high over longer runs, fine '
                  'frequency-offset tracking is the next refinement to add.'))
story.append(warn('<b>Radio safety and rules:</b> transmit only in a licence-free ISM '
                  'band that is legal in your country (for example 915 MHz in the US, '
                  '868 MHz in the EU, or 2.4 GHz), use the lowest gain that works, and '
                  'do not connect a transmitting antenna directly to the receiver '
                  'without an attenuator.'))

# 5. Command reference
story.append(box('5.  Command reference'))
story.append(sp(6))
story.append(dtable(
    ['Option', 'Meaning', 'Typical'],
    [['--mode', 'sim (no hardware) or hardware (real USRP)', 'hardware'],
     ['--freq', 'centre frequency in Hz', '915e6'],
     ['--rate', 'sample rate in samples/s', '1e6'],
     ['--txgain / --rxgain', 'transmit / receive gain in dB', '30-40'],
     ['--c', 'bottleneck width (data sent)', '4'],
     ['--args', "UHD device args, e.g. type=b200", "''"],
     ['--colorize', 'recover colour at the end', '(flag)']],
    [4.0 * cm, 8.6 * cm, 3.0 * cm]))
story.append(body('You can always dry-run the whole pipeline without hardware first, to '
                  'confirm the software is healthy:'))
story.append(code(['python sdr/usrp_loopback.py --mode sim --snr 12']))

# 6. What success looks like
story.append(box('6.  What success looks like'))
story.append(sp(6))
story.append(body('The pipeline below runs end to end; in the cabled and over-the-air '
                  'tests only the middle (the radio) is new. A good run recovers the '
                  'image with low BER, just like the simulation already does.'))
if os.path.exists(os.path.join(RES, 'sdr_pipeline.png')):
    story.append(fig('sdr_pipeline.png', width=16.0 * cm))
    story.append(cap('The full transmit / receive pipeline. The USRP steps (blue) are '
                     'what these instructions switch on.'))

# 7. Troubleshooting
story.append(box('7.  Troubleshooting', C_DARK))
story.append(sp(6))
story.append(dtable(
    ['Symptom', 'Likely fix'],
    [['uhd_find_devices finds nothing',
      'USB 3.0 port and cable; run uhd_images_downloader; check Device Manager'],
     ['import uhd fails in Python',
      'install into the project environment (conda-forge uhd); check PYTHONPATH'],
     ['High BER on the cabled test',
      'lower the TX gain (receiver saturating); check the attenuator value'],
     ['High BER over the air',
      'raise gains a little, move antennas closer, confirm both use the same freq/rate'],
     ['Frame not found / wrong image',
      'increase --rate headroom, verify TX and RX use identical sps/rolloff/span'],
     ['Overflow (O) or underflow (U) printed',
      'lower --rate, close other USB devices, use a faster USB 3.0 port']],
    [5.6 * cm, 10.0 * cm]))

doc = SimpleDocTemplate(os.path.join(OUT_DIR, 'USRP_Setup_Guide.pdf'), pagesize=A4,
                        topMargin=1.5 * cm, bottomMargin=1.5 * cm, leftMargin=1.8 * cm,
                        rightMargin=1.8 * cm, title='USRP Setup Guide',
                        author='Nam Khanh Tran')
doc.build(story)
print('Wrote', os.path.join(OUT_DIR, 'USRP_Setup_Guide.pdf'))
