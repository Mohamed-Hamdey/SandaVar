import numpy as np
from pathlib import Path
p = list(Path('data/poses').glob('*.npz'))[0]
print(f'Inspecting: {p.name}')
with np.load(p, allow_pickle=True) as z:
    print('Keys:', z.files)
    for k in z.files:
        arr = z[k]
        print(f'  {k}: shape={arr.shape}, dtype={arr.dtype}')