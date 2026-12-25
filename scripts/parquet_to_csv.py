"""Convert the training parquet to CSV for ea_sdk/replay.py (which reads CSV).

Full conversion is ~700 MB of text for Benchmark 2; only needed for the
local replay check of a train80-fitted package (replay scores the last
20% of the file it is given, so the CSV must keep the original row order).
"""
import argparse
from pathlib import Path

import pyarrow.csv as pc
import pyarrow.parquet as pq

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/data_snappy.parquet"))
    ap.add_argument("--out", type=Path, default=Path("data/train_benchmark_2.csv"))
    args = ap.parse_args()
    table = pq.read_table(args.data)
    pc.write_csv(table, str(args.out))
    print(f"Wrote {args.out} ({table.num_rows} rows x {table.num_columns} cols)")
