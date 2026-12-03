#!/usr/bin/env python3
"""Download the pinned public model in verified, resumable HTTP ranges."""
import concurrent.futures as futures
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
import requests
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'models/Qwen3-1.7B'
REPO = 'Qwen/Qwen3-1.7B'
REV = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
FILES = {
 'model-00001-of-00002.safetensors': (3441185608, '169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5'),
 'model-00002-of-00002.safetensors': (622329984, '912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9'),
}
CHUNK = 8*1024*1024
WORKERS = 24
DEST.mkdir(parents=True, exist_ok=True)
metadata = Path(snapshot_download(REPO, revision=REV, allow_patterns=['*.json','*.txt','*.jinja','*.model']))
for p in metadata.iterdir():
    if p.is_file() and not p.name.endswith('.safetensors'):
        shutil.copyfile(p, DEST/p.name)

for name, (size, expected_sha) in FILES.items():
    dest = DEST/name
    bitmap = DEST/(name+'.ranges.json')
    if dest.exists() and dest.stat().st_size == size and not bitmap.exists():
        digest = hashlib.sha256()
        with dest.open('rb') as existing:
            for block in iter(lambda: existing.read(8*1024*1024), b''): digest.update(block)
        if digest.hexdigest() == expected_sha:
            print(name, 'already present and SHA256 verified', flush=True)
            continue
    done = set(json.loads(bitmap.read_text()) if bitmap.exists() and dest.exists() and dest.stat().st_size == size else [])
    fd = os.open(dest, os.O_RDWR|os.O_CREAT, 0o644)
    os.ftruncate(fd, size)
    total = (size+CHUNK-1)//CHUNK
    lock = threading.Lock()
    def download(i):
        start, end = i*CHUNK, min((i+1)*CHUNK,size)-1
        url=f'https://huggingface.co/{REPO}/resolve/{REV}/{name}?part={i}'
        for attempt in range(6):
            try:
                response = requests.get(url, headers={'Range':f'bytes={start}-{end}', 'Accept-Encoding':'identity'}, timeout=(20,120))
                if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}' or len(response.content) != end-start+1:
                    raise ValueError(f'unexpected range: {response.status_code}, {response.headers.get("Content-Range")}, {len(response.content)}')
                if os.pwrite(fd, response.content, start) != len(response.content):
                    raise OSError('short write')
                with lock:
                    done.add(i)
                    tmp = bitmap.with_suffix('.tmp')
                    tmp.write_text(json.dumps(sorted(done)))
                    tmp.replace(bitmap)
                    if len(done)%20==0 or len(done)==total:
                        print(f'{name}: {len(done)}/{total} chunks', flush=True)
                return
            except Exception as exc:
                if attempt == 5:
                    raise RuntimeError(f'{name} chunk {i} failed') from exc
                time.sleep(1+attempt*2)
    try:
        with futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(download, (i for i in range(total) if i not in done)))
    finally:
        os.close(fd)
    sha=hashlib.sha256()
    with dest.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): sha.update(b)
    if sha.hexdigest()!=expected_sha:
        raise ValueError(f'SHA256 mismatch for {name}')
    print(name, 'SHA256 verified', flush=True)
    bitmap.unlink(missing_ok=True)
print('Model files are ready in', DEST)
