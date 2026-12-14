# Load the verified C1 norm-recovery worker before scoring or resuming.
import io
import zipfile
from hashlib import sha256

patch_path = WORKER_ROOT / 'src/phase5/b4_score.py'
current = sha256(patch_path.read_bytes()).hexdigest()
patched = '514bca7baf2af4d35c044c991752bd2d652ef35cd65ffcfe990148c52ccd1627'
if current != patched:
    if current != '548985104a5b2c0927d894b62b61eac92a9b640bb89a71cc68f2f9e1d7771ed9':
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
        worker = archive.read('src/phase5/b4_score.py')
    if sha256(worker).hexdigest() != patched:
        raise ValueError('C1 norm-recovery worker checksum differs.')
    patch_path.write_bytes(worker)
print('C1 norm-recovery worker verified.', flush=True)

command = [sys.executable, '-S', '-u'] + ['-m', 'src.phase5.b4_score',
           '--phase1-root', str(PHASE1_ROOT), '--plan', json.dumps(P5_TRACK_B_PLAN)]

def arg(flag, value, *, optional=False):
    if value is None or value == {}:
        if optional:
            return
        raise ValueError(f'Set {flag} with the completed receipt in cell 3.')
    command.extend((flag, value if isinstance(value, str) else json.dumps(value)))

arg('--model', MODEL)
arg('--e35', E35_RELEASES[MODEL])
arg('--e38', E38_RELEASES[MODEL])
arg('--b3', E38_B3_RESULTS[MODEL])
arg('--release', RESCUE_RELEASES.get(MODEL))

with subprocess.Popen(command, cwd=WORKER_ROOT, env=WORKER_ENV,
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, encoding='utf-8') as process:
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise RuntimeError('C1 worker stopped. See the diagnostic above.')
