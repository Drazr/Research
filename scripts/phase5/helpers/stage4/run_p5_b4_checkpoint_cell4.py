# Load the verified C1 norm-recovery worker before scoring or resuming.
import io
import zipfile
from hashlib import sha256

patch_path = WORKER_ROOT / 'src/phase5/b4_checkpoint.py'
current = sha256(patch_path.read_bytes()).hexdigest()
patched = 'c67c8ad81c1fcd5fafa9449568361e54ac613d27644db37cf378a5f322e86a5b'
if current != patched:
    if current != 'c16d91e6adf53fba0a58efeb0fa5a59b389e98367ebd3b0801d039915b109f85':
        raise RuntimeError('Unexpected C1 worker version.')
    patch_name = 'phase5-c1-norm-recovery-4352fc2d0431.zip'
    patch_file = PHASE1_ROOT / patch_name
    if patch_file.is_file():
        patch_bytes = patch_file.read_bytes()
    else:
        from google.colab import files
        print(f'Upload {patch_name}.', flush=True)
        patch_bytes = files.upload().get(patch_name, b'')
    if sha256(patch_bytes).hexdigest() != '4352fc2d043191f8f0a79d73ffacc58b36394df8a888975ee39528138d76064f':
        raise ValueError('C1 norm-recovery bundle checksum differs.')
    with zipfile.ZipFile(io.BytesIO(patch_bytes)) as archive:
        worker = archive.read('src/phase5/b4_checkpoint.py')
    if sha256(worker).hexdigest() != patched:
        raise ValueError('C1 norm-recovery worker checksum differs.')
    patch_path.write_bytes(worker)
print('C1 norm-recovery worker verified.', flush=True)

command = [sys.executable, '-S', '-u'] + ['-m', 'src.phase5.b4_checkpoint',
           '--phase1-root', str(PHASE1_ROOT), '--plan', json.dumps(P5_TRACK_B_PLAN)]

def arg(flag, value, *, optional=False):
    if value is None or value == {}:
        if optional:
            return
        raise ValueError(f'Set {flag} with the completed receipt in cell 3.')
    command.extend((flag, value if isinstance(value, str) else json.dumps(value)))

arg('--checkpoint', P5_B3_CHECKPOINT)
arg('--audit', P5_B4_AUDIT)
arg('--scores', SCORES)

with subprocess.Popen(command, cwd=WORKER_ROOT, env=WORKER_ENV,
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, encoding='utf-8') as process:
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise RuntimeError('C1 worker stopped. See the diagnostic above.')
