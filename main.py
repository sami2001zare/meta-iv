import time

import pandas as pd

from src.data import resolve_data_path

# --- Training file (CSV first; parquet accepted) ---
path = resolve_data_path()
t0 = time.perf_counter()
if path.suffix.lower() == ".parquet":
    df = pd.read_parquet(path, dtype_backend="pyarrow", engine="pyarrow")
    kind = "parquet"
else:
    df = pd.read_csv(path, low_memory=False)
    kind = "csv"
load_ms = (time.perf_counter() - t0) * 1000
print(f"{kind} load ({path}): {load_ms:8.1f} ms  shape={df.shape}")

