"""Run deepjscc_dota_full.ipynb end to end, headless, with the .venv Python:

    ../.venv/Scripts/python.exe run_full.py

Builds the patch files first (so their progress is visible in this script's output),
then executes the notebook in place. The notebook's outputs are saved even if a cell
fails; training itself checkpoints every epoch and resumes on re-run.
"""
import sys, time
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor, CellExecutionError
import build_patches

NB = 'deepjscc_dota_full.ipynb'

t0 = time.time()
print('building patches ...', flush=True)
build_patches.build()

print('executing notebook (training progress: results_full/train_*.log) ...', flush=True)
nb = nbformat.read(NB, as_version=4)
try:
    ExecutePreprocessor(timeout=None, kernel_name='python3').preprocess(nb, {'metadata': {'path': '.'}})
    ok = True
except CellExecutionError as e:
    ok = False
    print('CELL FAILED:', str(e)[-2000:], flush=True)
nbformat.write(nb, NB)
print(f'{"finished" if ok else "stopped on error"} after {(time.time() - t0) / 3600:.2f} h; '
      f'outputs saved in {NB}', flush=True)
sys.exit(0 if ok else 1)
