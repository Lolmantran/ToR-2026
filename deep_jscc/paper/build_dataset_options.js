// Simple one-page-ish memo: 4 scenario/dataset options for the next Deep-JSCC
// paper, with clickable dataset links, to send to the supervisor.
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, ExternalHyperlink, AlignmentType,
  HeadingLevel, LevelFormat,
} = require('C:/nvm4w/nodejs/node_modules/docx');

const PAGE = {
  size: { width: 12240, height: 15840 },            // US Letter
  margin: { top: 1080, bottom: 1080, left: 1200, right: 1200 },
};

const title = (t) => new Paragraph({
  heading: HeadingLevel.TITLE,
  spacing: { after: 160 },
  children: [new TextRun({ text: t, bold: true, size: 32 })],
});
const intro = (t) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 220 },
  children: [new TextRun({ text: t, size: 22 })],
});
const h2 = (t) => new Paragraph({
  heading: HeadingLevel.HEADING_2,
  spacing: { before: 260, after: 80 },
  children: [new TextRun({ text: t, bold: true, size: 24, color: '2C3E50' })],
});
const body = (t) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 80 },
  children: [new TextRun({ text: t, size: 22 })],
});
const metric = (t) => new Paragraph({
  spacing: { after: 60 },
  children: [
    new TextRun({ text: 'Downstream metric: ', italics: true, size: 22 }),
    new TextRun({ text: t, italics: true, size: 22 }),
  ],
});
function linkItem(label, url) {
  return new Paragraph({
    numbering: { reference: 'links', level: 0 },
    spacing: { after: 40 },
    children: [
      new ExternalHyperlink({
        link: url,
        children: [new TextRun({ text: label, style: 'Hyperlink',
          color: '0563C1', underline: {} })],
      }),
    ],
  });
}

const doc = new Document({
  styles: { default: { document: { run: { font: 'Times New Roman', size: 22 } } } },
  numbering: {
    config: [{
      reference: 'links',
      levels: [{ level: 0, format: LevelFormat.BULLET, text: '\u2022',
                alignment: AlignmentType.LEFT,
                style: { paragraph: { indent: { left: 400, hanging: 200 } } } }],
    }],
  },
  sections: [{
    properties: { page: PAGE },
    children: [
      title('Deep-JSCC: Candidate Scenarios and Datasets'),
      intro(
        'Following the reference paper\u2019s pattern (nighttime vehicle detection: a real '
        + 'deployment scenario, a dataset built for that exact condition, and a task '
        + 'metric rather than raw image quality), here are four candidate directions for '
        + 'the next Deep-JSCC paper, each with real, currently available Kaggle datasets.'),

      h2('1. Disaster response \u2014 damage assessment over an emergency link'),
      body(
        'After a hurricane or flood, cellular and power infrastructure is degraded, so '
        + 'damage-assessment images must travel over whatever emergency or satellite '
        + 'link is left \u2014 exactly when a noisy channel matters most, and when JSCC\u2019s '
        + 'graceful degradation versus JPEG\u2019s cliff has a real consequence: a responder '
        + 'needs some picture, not zero.'),
      linkItem('Satellite Images of Hurricane Damage (Kaggle)',
        'https://www.kaggle.com/datasets/kmader/satellite-images-of-hurricane-damage'),
      linkItem('Aerial Imagery Dataset \u2013 FloodNet Challenge (Kaggle)',
        'https://www.kaggle.com/datasets/aletbm/aerial-imagery-dataset-floodnet-challenge'),
      metric('damaged / undamaged classification accuracy versus channel SNR.'),

      h2('2. Wildlife conservation \u2014 camera traps in the field'),
      body(
        'Camera traps in remote wilderness run for months on small batteries and report '
        + 'back over satellite or LoRa \u2014 an extremely tight power and bandwidth budget, '
        + 'which makes JSCC\u2019s data-saving story land harder than almost any other '
        + 'scenario. It is also a genuinely fresh application area, distinct from the '
        + 'driving/traffic datasets already common in this space.'),
      linkItem('iWildCam competition dataset (~200k camera-trap images, 182 species)',
        'https://github.com/visipedia/iwildcam_comp'),
      metric('species classification accuracy versus SNR / bytes transmitted.'),

      h2('3. Precision agriculture \u2014 crop monitoring over LoRa'),
      body(
        'Farms without cellular coverage use LoRa (payloads often only 50\u2013250 bytes) '
        + 'to send crop-health images back to a base station \u2014 an even more extreme '
        + 'bandwidth constraint than typical wireless, and a concrete number worth citing '
        + 'directly in the paper\u2019s introduction.'),
      linkItem('Corn Disease Drone Images (Kaggle)',
        'https://www.kaggle.com/datasets/alexanderyevchenko/corn-disease-drone-images'),
      linkItem('UAV-Based Agricultural Image Dataset (Kaggle)',
        'https://www.kaggle.com/datasets/ziya07/uav-based-agricultural-image-dataset'),
      metric('crop disease classification accuracy versus channel SNR.'),

      h2('4. Maritime / disaster search-and-rescue via drone'),
      body(
        'Drones scanning water or disaster zones for survivors transmit over a power- '
        + 'and range-constrained link, where losing the picture at the wrong moment has '
        + 'an obvious human cost \u2014 a strong, easy-to-motivate framing for why graceful '
        + 'degradation matters.'),
      linkItem('AFO \u2013 Aerial dataset of floating objects (40k annotated persons/objects, Kaggle)',
        'https://www.kaggle.com/datasets/jangsienicajzkowy/afo-aerial-dataset-of-floating-objects'),
      linkItem('SARD \u2013 Search and Rescue Dataset (Kaggle)',
        'https://www.kaggle.com/datasets/nikolasgegenava/sard-search-and-rescue'),
      metric('person-detection recall versus channel SNR.'),

      h2('Recommendation'),
      body(
        'Option 1 (disaster response) or option 2 (wildlife conservation) are the '
        + 'strongest starting points: both have a scenario where the reason wireless '
        + 'robustness matters is immediately obvious, matching how well the nighttime-'
        + 'vehicle paper\u2019s framing worked. Note: all four datasets are higher-resolution '
        + 'RGB images than the current STL-10 setup (96x96 grayscale), so whichever is '
        + 'chosen will need resizing/cropping and retraining Deep-JSCC from scratch at '
        + 'the new resolution.'),
    ],
  }],
});

const out = path.join(__dirname, 'Dataset_Scenario_Options.docx');
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(out, buf);
  console.log('Wrote', out);
});
