"""Pause GPU work while the laptop GPU is too hot (the earlier runs crashed at 86-87 C)."""
import subprocess, time

HOT_C, COOL_C = 82, 72


def temperature():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def cool_down(log=print):
    """If the GPU is at or above HOT_C, sleep until it is back to COOL_C. Returns seconds waited."""
    t = temperature()
    if t is None or t < HOT_C:
        return 0
    log(f'GPU at {t} C: pausing until {COOL_C} C')
    t0 = time.time()
    while (t := temperature()) is not None and t > COOL_C:
        time.sleep(5)
    log(f'GPU back to {t} C after {time.time() - t0:.0f} s')
    return time.time() - t0
