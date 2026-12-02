"""Reduce the full Twitch dataset (6.9 GB, 15.5M users) to two small tables.

Run on the remote workstation (rappel). Why we need it: in the 100k-user sample a small
streamer often looks "live" only because the very user we are predicting is in their chat,
which leaks the answer. The full dataset tells us who is truly live and how many people
are watching, independently of our sampled users.

Outputs (restricted to the 162,625 streamers that appear in the 100k benchmark):
  streams.parquet      one row per broadcast: stream id, streamer index, first/last step
  live_counts.parquet  (step, streamer index, viewers) for every step a streamer had viewers

Usage: python 00_reduce_full_dataset.py <full_a.csv.gz> <vocab.txt> <out_dir>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

T = 6148
full_path, vocab_path, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)

names = pd.read_csv(vocab_path, header=None, keep_default_na=False)[0].values
NV = len(names)
cat = pd.CategoricalDtype(categories=names)          # streamer name -> sorted index, NaN if unknown
counts = np.zeros(T * NV, dtype=np.int32)            # flat (step, streamer) viewer counter, ~4 GB
stream_parts = []
n_rows = n_kept = 0
t0 = time.time()

reader = pd.read_csv(full_path, header=None, names=["user", "stream", "streamer", "start", "stop"],
                     usecols=["stream", "streamer", "start", "stop"], chunksize=20_000_000,
                     dtype={"stream": np.int64, "streamer": str, "start": np.int32, "stop": np.int32},
                     keep_default_na=False)
for chunk in reader:
    n_rows += len(chunk)
    item = chunk.streamer.astype(cat).cat.codes.values.astype(np.int64)
    keep = item >= 0
    c = chunk.loc[keep, ["stream", "start", "stop"]].copy()
    c["item"] = item[keep]
    n_kept += len(c)

    stream_parts.append(c.groupby("stream").agg(item=("item", "first"), first=("start", "min"),
                                                last=("stop", "max")))

    # expand each [start, stop) interval into the steps it covers, then count per (step, item)
    dur = (c.stop - c.start).values.astype(np.int64)
    offs = np.arange(dur.sum()) - np.repeat(np.cumsum(dur) - dur, dur)
    steps = np.repeat(c.start.values.astype(np.int64), dur) + offs
    keys = steps * NV + np.repeat(c.item.values, dur)
    uk, uc = np.unique(keys, return_counts=True)
    counts[uk] += uc.astype(np.int32)
    print(f"{n_rows/1e6:7.1f}M rows read, {n_kept/1e6:7.1f}M kept, {time.time()-t0:6.0f}s", flush=True)

streams = pd.concat(stream_parts).groupby(level=0).agg(item=("item", "first"), first=("first", "min"),
                                                       last=("last", "max")).reset_index()
streams.to_parquet(out_dir / "streams.parquet", index=False)

nz = np.flatnonzero(counts)
live = pd.DataFrame({"step": (nz // NV).astype(np.int16), "item": (nz % NV).astype(np.int32),
                     "viewers": counts[nz]})
live.to_parquet(out_dir / "live_counts.parquet", index=False)
print(f"done: {n_rows:,} rows, {n_kept:,} for vocab streamers, {len(streams):,} streams, "
      f"{len(live):,} (step, streamer) live cells, {time.time()-t0:.0f}s")
