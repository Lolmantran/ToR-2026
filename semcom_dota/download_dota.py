"""Download only the DOTA-v1.0 training split (images + horizontal-box labels) from
the Kaggle mirror shadow4ever/dota-dataset-complete-new, file by file.

Kaggle only offers the whole 21 GB dataset as one zip; the train split alone is
10.7 GB. Resumable: files already on disk at the expected size are skipped, so the
script can simply be re-run after an interruption.

Usage:
    python download_dota.py          # 2 parallel downloads (default)
    python download_dota.py 1        # slower but gentler if Kaggle still rate-limits

Output:
    data/dota_v1/train/images/P*.png
    data/dota_v1/train/labelTxt/P*.txt
"""
import os, sys, time, zipfile, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from kaggle.api.kaggle_api_extended import KaggleApi

WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 2   # 6 triggered HTTP 429 rate limits
_local = threading.local()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, 'data', 'dota_v1')
DATASET = 'shadow4ever/dota-dataset-complete-new'
PREFIX = 'DOTA_DATASET(SELF_MADE)/training_set_dota/'
DEST = {'dota_images': os.path.join(ROOT, 'train', 'images'),
        'trainset_reclabelTxt': os.path.join(ROOT, 'train', 'labelTxt')}


def wanted_files():
    """(remote path, expected bytes, local dir) for every train image and label."""
    with open(os.path.join(ROOT, 'kaggle_file_list.txt')) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2 or not parts[0].startswith(PREFIX):
                continue
            sub = parts[0][len(PREFIX):].split('/')[0]
            if sub in DEST:
                yield parts[0], int(parts[1]), DEST[sub]


def api():
    if not hasattr(_local, 'api'):
        _local.api = KaggleApi()
        _local.api.authenticate()
    return _local.api


def fetch(remote, size, dest):
    """Download one file, retrying; returns an error string or None."""
    local = os.path.join(dest, os.path.basename(remote))
    for attempt in range(6):
        try:
            api().dataset_download_file(DATASET, remote, path=dest, force=True, quiet=True)
            zipped = local + '.zip'
            if os.path.exists(zipped):              # some files arrive zipped
                with zipfile.ZipFile(zipped) as z:
                    z.extractall(dest)
                os.remove(zipped)
            if os.path.getsize(local) != size:
                raise IOError(f'size {os.path.getsize(local)} != {size}')
            return None
        except Exception as e:
            if attempt == 5:
                return str(e)
            # 429 = Kaggle rate limit: back off for a minute or more, not seconds
            time.sleep(60 * (attempt + 1) if '429' in str(e) else 5 * (attempt + 1))


def main():
    files = sorted(wanted_files(), key=lambda t: t[1])   # small labels first
    for d in DEST.values():
        os.makedirs(d, exist_ok=True)
    total = sum(s for _, s, _ in files)
    todo = [f for f in files
            if not (os.path.exists(os.path.join(f[2], os.path.basename(f[0])))
                    and os.path.getsize(os.path.join(f[2], os.path.basename(f[0]))) == f[1])]
    done_bytes = total - sum(s for _, s, _ in todo)
    print(f'{len(files)} files, {total / 1e9:.2f} GB; {len(todo)} still to download', flush=True)

    failed, t0 = [], time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        futs = {pool.submit(fetch, *f): f for f in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            remote, size, _ = futs[fut]
            err = fut.result()
            if err:
                failed.append(remote)
                print(f'FAILED {remote}: {err}', flush=True)
            done_bytes += size
            if i % 25 == 0 or i == len(todo):
                el = time.time() - t0
                print(f'[{i}/{len(todo)}] {done_bytes / 1e9:.2f}/{total / 1e9:.2f} GB, '
                      f'{el / 60:.1f} min elapsed', flush=True)

    print(f'finished: {len(files) - len(failed)} ok, {len(failed)} failed', flush=True)
    if failed:
        print('re-run the script to retry the failed files', flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
