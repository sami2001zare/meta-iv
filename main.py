import time
import pandas as pd

# --- Parquet ---
t0 = time.perf_counter()
dataPRQ = pd.read_parquet(
    'data/data_snappy.parquet',
    dtype_backend='pyarrow',
    engine='pyarrow',
)
prq_ms = (time.perf_counter() - t0) * 1000
print(f"Parquet load: {prq_ms:8.1f} ms")

