from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import floor
from pathlib import Path
from posixpath import basename

import matplotlib.pyplot as plot
import numpy as np
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from scipy.io import mmread


def row_lengths(file_path):
    matrix = mmread(file_path).tocsc()  # type: ignore
    return np.diff(matrix.indptr)


dir = Path("dataset/suitsparse")

avg_row_len_step = 0.25
avg_row_len = defaultdict(int)

row_len_step = 32
row_len = defaultdict(int)

std_step = 0.25
std = defaultdict(int)

rng_step = 32
rng = defaultdict(int)

with Progress(
    TextColumn("{task.description}"),
    SpinnerColumn(),
    BarColumn(),
    TextColumn("{task.completed}/{task.total}"),
) as progress:
    task = progress.add_task("Processing...", total=len([p for p in dir.glob("*")]))
    completed = 0

    with ThreadPoolExecutor() as executor:
        futs = {
            executor.submit(row_lengths, p / (basename(p) + ".mtx")): p
            for p in dir.glob("*")
        }

        for fut in as_completed(futs):
            try:
                lens = fut.result()

                avg = float(np.mean(lens))
                avg_row_len[floor(avg / avg_row_len_step) * avg_row_len_step] += 1

                row_len.update(Counter((lens // row_len_step * row_len_step).tolist()))

                s = float(np.std(lens))
                std[floor(s / std_step) * std_step] += 1

                r = int(np.max(lens) - np.min(lens))
                rng[int(r // rng_step * rng_step)] += 1

                completed += 1
                progress.update(task, completed=completed, description=str(futs[fut]))

            except Exception as e:
                print(e, futs[fut])


plot.bar(
    list(avg_row_len.keys()),
    list(avg_row_len.values()),
    align="edge",
    width=avg_row_len_step,
)
plot.xscale("log", base=2)
plot.savefig("average_row_length.png")
plot.cla()

plot.bar(list(row_len.keys()), list(row_len.values()), align="edge", width=row_len_step)
plot.xscale("log")
plot.yscale("log")
plot.savefig("row_length.png")
plot.cla()

plot.bar(list(std.keys()), list(std.values()), align="edge", width=std_step)
plot.xscale("log")
plot.savefig("std.png")
plot.cla()

plot.bar(list(rng.keys()), list(rng.values()), align="edge", width=rng_step)
plot.xscale("log", base=2)
plot.savefig("range.png")
plot.cla()
