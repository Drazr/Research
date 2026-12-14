# Run after cells 2 and 3 of the C1 Aya GPU notebook.
from hashlib import sha256
import json

if MODEL != 'aya' or SMOKE_ONLY or TUNE_ONLY:
    raise ValueError('Set MODEL = "aya", SMOKE_ONLY = False, TUNE_ONLY = False in cell 3.')
saved_smoke = PHASE1_ROOT / 'phase5/track_b/outputs/b4/rescue/aya/8c165e672a8ccb1c19f422b2bb71acc85ce5aca940d46802dd58be22b0074a63/smoke/20261130T094509Z-b6821f8a812e4daea5092e274cd0cf32/_COMPLETE.json'
if not saved_smoke.is_file() or sha256(saved_smoke.read_bytes()).hexdigest() != 'c1c866eb1f7ce64db800c28c3e558ce18218ac661476820fc1e22ef0dd5e2561':
    raise RuntimeError('The registered Aya smoke receipt is missing or changed. Resume stopped.')

saved_run = saved_smoke.parents[2]
completed = []
for lane, count in [('sweep_00', 17), ('sweep_01', 17), ('sweep_02', 17), ('sweep_03', 17), ('sweep_04', 17), ('sweep_05', 17), ('sweep_06', 17), ('sweep_07', 17), ('sweep_08', 15)]:
    for index in range(count):
        directory = saved_run / 'dev-s' / lane / f'{index*256:05d}'
        markers = list(directory.glob('*/_COMPLETE.json'))
        if len(markers) != 1:
            raise RuntimeError(f'Expected one logged Aya chunk in {directory}. Resume stopped.')
        marker = markers[0]
        completed.append(dict(path=marker.relative_to(PHASE1_ROOT).as_posix(),
                              sha256=sha256(marker.read_bytes()).hexdigest()))
encoded = json.dumps(completed, sort_keys=True, separators=(',', ':')).encode()
if sha256(encoded).hexdigest() != 'e9f494d02b05231e933f8ca1974f81e2b8902beb287ee02e23bb15ef1dc34250':
    raise RuntimeError('Visible Aya DEV-S receipts differ from the saved log. Resume stopped.')
print(f'Aya DEV-S log verified: {len(completed)} saved chunks.', flush=True)

screen_receipts = []
for lane, saved_rows in [('rescue', 20156), ('random', 2688), ('neutral', 768)]:
    for offset in range(0, saved_rows, 256):
        directory = saved_run / 'screen' / lane / f'{offset:05d}'
        markers = list(directory.glob('*/_COMPLETE.json'))
        if len(markers) != 1:
            raise RuntimeError(f'Expected one logged Aya SCREEN chunk in {directory}. Resume stopped.')
        marker = markers[0]
        screen_receipts.append(dict(path=marker.relative_to(PHASE1_ROOT).as_posix(),
                                    sha256=sha256(marker.read_bytes()).hexdigest()))
encoded = json.dumps(screen_receipts, sort_keys=True, separators=(',', ':')).encode()
if sha256(encoded).hexdigest() != '35f839ddeaa1dc94cd69890f4cc524cbfe8fab1c0166ee1b1232b9f5a3ec205a':
    raise RuntimeError('Visible Aya SCREEN receipts differ from the saved log. Resume stopped.')
print(f'Aya SCREEN log verified: {len(screen_receipts)} saved chunks.', flush=True)

# Load the verified C1 norm-recovery worker before scoring or resuming.
import io
import zipfile
from hashlib import sha256

patch_path = WORKER_ROOT / 'src/phase5/b4_rescue_gpu.py'
current = sha256(patch_path.read_bytes()).hexdigest()
patched = '60c36aa5667a5d5a8992c01604f13cdffd26398fa669d5b0892187579668b6fa'
if current != patched:
    if current != '1f3b9d332fae811244d154a004c25711bf57d1644566ca4f34eae9971c82793e':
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
        worker = archive.read('src/phase5/b4_rescue_gpu.py')
    if sha256(worker).hexdigest() != patched:
        raise ValueError('C1 norm-recovery worker checksum differs.')
    patch_path.write_bytes(worker)
print('C1 norm-recovery worker verified.', flush=True)

from pathlib import PurePosixPath

if MODEL not in ('qwen', 'gemma', 'aya'):
    raise ValueError(f'Unexpected model in cell 3: {MODEL!r}')
spec = RESCUE_SPECS.get(MODEL)
if not spec or PurePosixPath(spec['path']).parts[:5] != ('phase5', 'track_b', 'plans', 'b4_rescue', MODEL):
    raise ValueError(f'Cell 3 must select the {MODEL} FIT spec')
print(f'Launching C1 worker for {MODEL}; SMOKE_ONLY={SMOKE_ONLY}; TUNE_ONLY={TUNE_ONLY}', flush=True)

from hashlib import sha256

spec_env = os.environ.copy()
marker = PHASE1_ROOT / spec['path']
spec_root = None
if not marker.is_file() and MODEL in ('qwen', 'gemma'):
    import io
    import zipfile

    bundle_name = 'p5-c1-fit-specs-648c0efacc13.zip'
    bundle_sha256 = '648c0efacc13508d4559b2a17e7dfa67dac3a8aec3dfac132d2f05e0b350b210'
    spec_root = WORKER_ROOT / 'verified-fit-specs'
    marker = spec_root / spec['path']
    if not marker.is_file():
        bundle = PHASE1_ROOT / bundle_name
        if bundle.is_file():
            payload = bundle.read_bytes()
        else:
            from google.colab import files
            print(f'Upload {bundle_name} to use the verified FIT spec.', flush=True)
            payload = files.upload().get(bundle_name, b'')
        if sha256(payload).hexdigest() != bundle_sha256:
            raise ValueError('FIT spec ZIP checksum differs.')
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            raw = archive.read(spec['path'])
            if sha256(raw).hexdigest() != spec['sha256']:
                raise ValueError('FIT spec manifest checksum differs.')
            listing = json.loads(raw)['files']
            for filename, expected in listing.items():
                if PurePosixPath(filename).parts != (filename,):
                    raise ValueError('Unexpected FIT spec payload path.')
                data = archive.read(str(PurePosixPath(spec['path']).parent / filename))
                if sha256(data).hexdigest() != expected:
                    raise ValueError(f'FIT spec payload checksum differs: {filename}')
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.with_name(filename).write_bytes(data)
            marker.write_bytes(raw)
    spec_env['P5_C1_SPEC_ROOT'] = str(spec_root)
    print(f'Using the verified local {MODEL} FIT spec.', flush=True)
elif not marker.is_file():
    from google.colab import drive
    print(f'{MODEL} FIT spec is missing on this mount. Refreshing Drive once.', flush=True)
    drive.mount('/content/drive', force_remount=True)
if not marker.is_file():
    raise FileNotFoundError(f'{MODEL} FIT spec is still missing: {marker}')
if sha256(marker.read_bytes()).hexdigest() != spec['sha256']:
    raise ValueError(f'{MODEL} FIT spec manifest checksum differs: {marker}')
print(f'{MODEL} FIT spec manifest verified.', flush=True)

if MODEL == 'aya':
    worker_path = WORKER_ROOT / 'src/phase5/b2_adapter.py'
    current = worker_path.read_bytes()
    current_sha256 = sha256(current).hexdigest()
    if current_sha256 == '43cfae0c70556cdaaf4845041185c9cbf9783c58bc2d9b394f09998f859524d0':
        patched = current.replace(b'Aya(store.root, AYA["revision"], large_gpu=large_gpu)', b'Aya(store.root, AYA["revision"], **({"large_gpu": True} if large_gpu else {}))')
        if sha256(patched).hexdigest() != 'e3a88c40d22aef2d3ce4c648dbe2b064c83ff22ba44c31eb4120264ed56bb186':
            raise RuntimeError('Aya L4 compatibility patch checksum differs.')
        worker_path.write_bytes(patched)
    elif current_sha256 != 'e3a88c40d22aef2d3ce4c648dbe2b064c83ff22ba44c31eb4120264ed56bb186':
        raise RuntimeError('Unexpected C1 adapter version.')
    print('Aya L4 adapter compatibility fix verified.', flush=True)

entry = ['-c', "import os\nfrom copy import copy\nfrom src.phase5 import b4_rescue_gpu as gpu\nfrom src.stage3.artifacts import Store\n\nif os.environ.get('P5_C1_SPEC_ROOT'):\n    load_original = gpu.load_spec\n\n    def load_local_fit_spec(ctx, ref):\n        local = copy(ctx)\n        local.store = Store(os.environ['P5_C1_SPEC_ROOT'], ctx.store.protocol)\n        local.store.dataset = ctx.store.dataset\n        return load_original(local, ref)\n\n    gpu.load_spec = load_local_fit_spec\n\nclass ResumeRunner(gpu.Runner):\n    def run(self):\n        if self.run_key != '8c165e672a8ccb1c19f422b2bb71acc85ce5aca940d46802dd58be22b0074a63':\n            raise RuntimeError('Run identity differs from the saved Aya run. Resume stopped.')\n        verified_smoke = self.smoke()\n        if verified_smoke != {'path': 'phase5/track_b/outputs/b4/rescue/aya/8c165e672a8ccb1c19f422b2bb71acc85ce5aca940d46802dd58be22b0074a63/smoke/20261130T094509Z-b6821f8a812e4daea5092e274cd0cf32/_COMPLETE.json', 'sha256': 'c1c866eb1f7ce64db800c28c3e558ce18218ac661476820fc1e22ef0dd5e2561'}:\n            raise RuntimeError('Aya smoke receipt differs from the registered run. Resume stopped.')\n        return super().run()\n\ngpu.Runner = ResumeRunner\ngpu.main()\n"]
command = [WORKER_PYTHON, '-u', *entry,
           '--phase1-root', str(PHASE1_ROOT), '--plan', json.dumps(P5_TRACK_B_PLAN)]

def arg(flag, value, *, optional=False):
    if value is None or value == {}:
        if optional:
            return
        raise ValueError(f'Set {flag} with the completed receipt in cell 3.')
    command.extend((flag, value if isinstance(value, str) else json.dumps(value)))

arg('--model', MODEL)
arg('--checkpoint', P5_B3_CHECKPOINT)
arg('--e35', E35_RELEASES[MODEL])
arg('--e38', E38_RELEASES[MODEL])
arg('--spec', RESCUE_SPECS.get(MODEL))

if SMOKE_ONLY and TUNE_ONLY:
    raise ValueError('Select at most one limited run mode.')
if SMOKE_ONLY:
    command.append('--smoke-only')
if TUNE_ONLY:
    command.append('--tune-only')

with subprocess.Popen(command, cwd=WORKER_ROOT, env=spec_env,
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, encoding='utf-8') as process:
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise RuntimeError('C1 worker stopped. See the diagnostic above.')
