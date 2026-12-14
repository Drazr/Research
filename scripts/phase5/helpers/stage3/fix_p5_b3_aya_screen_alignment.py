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
