"""Run every step behind the paper's simulation results, in order. Each step checkpoints
and resumes, so re-running after a crash or reboot continues where it stopped.

    ../.venv/Scripts/python.exe run_paper_pipeline.py      (log: results_paper/pipeline.log)
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [['train_classifier.py', '--variant', 'clean'],
         ['train_jscc_rician.py'],
         ['train_classifier.py', '--variant', 'jscc'],
         ['run_experiments.py']]
os.makedirs(os.path.join(HERE, 'results_paper'), exist_ok=True)
log = open(os.path.join(HERE, 'results_paper', 'pipeline.log'), 'a')
for step in STEPS:
    t0 = time.time()
    log.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] start {" ".join(step)}\n'); log.flush()
    r = subprocess.run([sys.executable, '-u'] + step, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    log.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {" ".join(step)} exit {r.returncode} '
              f'after {(time.time() - t0) / 60:.1f} min\n'); log.flush()
    if r.returncode:
        sys.exit(r.returncode)
