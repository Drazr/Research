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
