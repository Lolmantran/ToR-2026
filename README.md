# ToR-2026
Learning to Communicate: An End-to-End Deep Learning Approach for Image Transmission and Classification

UNSW Taste of Research 2026. Deep joint source-channel coding (Deep JSCC) for image transmission,
from grayscale STL-10 experiments and USRP hardware tests to a goal-oriented satellite-to-ground
object recognition system on the DOTA aerial dataset.

## Repository layout

| Folder | Contents |
|---|---|
| `main/` | Week 2: JPEG over a noisy (AWGN) channel, bit-stream walkthrough on STL-10 |
| `srcnn/` | SRCNN super-resolution baseline |
| `reproduce/` | Reproduction of the unsupervised Cycle-CNN remote-sensing super-resolution paper |
| `deep_jscc/` | Grayscale Deep JSCC on STL-10: training, bottleneck sweep, USRP over-the-air experiments (`sdr/`), Gradio demo, paper draft |
| `semcom_dota/` | Goal-oriented grayscale Deep JSCC (G-D-JSCC) on DOTA: object classifier, fading channels, 16-QAM latent, LDPC baseline, IEEE paper and poster |

Datasets, checkpoints, figures and PDFs are not tracked (see `.gitignore`); every script regenerates them.

## Satellite paper (`semcom_dota/`)

```bash
pip install -r semcom_dota/requirements.txt
cd semcom_dota
```

1. **Data:** `download_dota.py` (Kaggle mirror), `prepare_gray.py`, `build_patches.py`, `build_chips.py`.
2. **Stage 1, AWGN training:** `run_full.py` runs `deepjscc_dota_full.ipynb`.
3. **Stages 2 to 5:** `run_paper_pipeline.py` trains the clean classifier, fine-tunes on Rician fading,
   adapts the classifier to reconstructions and runs the main sweep (`run_experiments.py`).
4. **Quantized latent (16-QAM):** `train_jscc_rician.py 2`. The paper uses the checkpoint from epoch 5.
5. **Revision experiments:** `run_experiments_v2.py rician awgn`. The bit-level LDPC code is in `ldpc.py` and `run_ldpc.py`.
6. **Paper:** `paper/collect_numbers.py`, `paper/data_volume.py`, `paper/model_stats.py`, then the figure
   scripts (`paper/make_ieee_figures.py`, `paper/make_fig1.py`, `paper/make_arch3d.py`). Then build the
   Word file with Node.js:

   ```bash
   cat paper/_helpers.js paper/_content.js > paper/build_paper.js && node paper/build_paper.js
   ```
7. **Poster:** `poster/make_poster_figs.py`, then `poster/build_poster.py`.

Training scripts checkpoint every epoch and resume on re-run; `gpu_guard.py` pauses training when the GPU runs hot.
