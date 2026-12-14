# Replace cell 4 in the Aya B3 representation notebook with this cell.
if 'WORKER_ROOT' not in globals() or 'WORKER_ENV' not in globals():
    raise RuntimeError("Run Aya B3 notebook cells 2 and 3 before cell 4.")

# Apply once after Aya B3 setup and before rerunning cell 4.
from hashlib import sha256

worker_path = WORKER_ROOT / 'src/phase5/b3_aya_repr.py'
current = worker_path.read_bytes()
current_digest = sha256(current).hexdigest()
if current_digest == 'eb3fe9db532b6482a0bcb8ee403c20950c97ad131df7dff65e1a080dd59f34bb':
    patched = current.replace(b'    ctx.inputs.extend([AYA_SCREEN, anchor["plan"], anchor["readiness"], ctx.plan["aya"]["value"]["heads"]])', b'    head_release = plan["aya"]["heads"]\n    ctx.store.marker(head_release, "postlim_aya_heads")\n    ctx.inputs.extend([AYA_SCREEN, anchor["plan"], anchor["readiness"], head_release])')
    if sha256(patched).hexdigest() != '62a9dfd73596c4fb740f4a89c044d7efed20aace2101f05f40d6f10830fa5b0a':
        raise RuntimeError("Unexpected Aya worker patch output")
    worker_path.write_bytes(patched)
elif current_digest != '62a9dfd73596c4fb740f4a89c044d7efed20aace2101f05f40d6f10830fa5b0a':
    raise RuntimeError("Unexpected Aya B3 worker version")
print("Aya B3 head-reference fix verified.")

# Run after B3 setup and before cell 4.
from hashlib import sha256

worker_path = WORKER_ROOT / 'src/phase5/b3_common.py'
current = worker_path.read_bytes()
current_digest = sha256(current).hexdigest()
if current_digest == '94995622a5efc2c52ed8381f4fdccdc2d4e75759118c4fbd846506d708a6917b':
    for old_block, new_block in [(b'        check(order == self.ids, "Aya P1B score rows differ")\n', b'        # P1B publishes its parity sample first, ahead of the remaining SCREEN batches.\n        positions = {image_id: i for i, image_id in enumerate(order)}\n        check(len(positions) == len(order) == len(self.ids) and set(positions) == set(self.ids),\n              "Aya P1B score rows are missing, duplicate, or foreign")\n        aligned = [positions[image_id] for image_id in self.ids]\n'), (b'        return {k: (np.concatenate(v), valid[heads.index((k[0], k[2]))][self.primary]) for k, v in result.items()}\n', b'        return {k: (np.concatenate(v)[aligned], valid[heads.index((k[0], k[2]))][self.primary])\n                for k, v in result.items()}\n')]:
        current = current.replace(old_block, new_block)
    if sha256(current).hexdigest() != '09192ae2e322c0eb69bd8690430d75425e7216d846e478d9b2bd085e3cd4deeb':
        raise RuntimeError("Unexpected Aya SCREEN alignment patch output")
    worker_path.write_bytes(current)
elif current_digest != '09192ae2e322c0eb69bd8690430d75425e7216d846e478d9b2bd085e3cd4deeb':
    raise RuntimeError("Unexpected B3 common worker version")
print("Aya B3 SCREEN alignment fix verified.")

command = [sys.executable, '-S', '-u', '-m', 'src.phase5.b3_aya_repr',
           '--phase1-root', str(PHASE1_ROOT), '--plan', json.dumps(P5_TRACK_B_PLAN)]

def arg(flag, value):
    command.extend((flag, value if isinstance(value, str) else json.dumps(value)))

arg('--model', MODEL)
arg('--sublane', SUBLANE)
for flag, value in (('--e31', E31_RELEASE), ('--e23', E23_RELEASE), ('--e35', E35_RELEASE)):
    if value is not None:
        arg(flag, value)

with subprocess.Popen(command, cwd=WORKER_ROOT, env=WORKER_ENV,
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, encoding='utf-8') as process:
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise RuntimeError('B3 worker stopped. See the preceding diagnostic.')
