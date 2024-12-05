import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import floor
from os import PathLike
from pathlib import Path
from posixpath import basename
from typing import Annotated

import click
import matplotlib.pyplot as plot
import numpy as np
import typer
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from scipy.io import mmread


def row_lengths_mtx(file_path: PathLike):
    matrix = mmread(file_path).tocsc()  # type: ignore
    return np.diff(matrix.indptr)


def row_lengths_smtx(file_path: PathLike):
    with open(file_path, "r") as f:
        next(f)
        row_offset = np.fromstring(f.readline(), sep=" ", dtype=int)
        return row_offset[1:] - row_offset[:-1]


def main(
    dataset: Annotated[str, typer.Argument(click_type=click.Choice(["dlmc", "ssmc"]))],
):
    if dataset == "dlmc":
        paths = [p for p in Path("dataset/dlmc").rglob("*.smtx")]
        row_lengths = row_lengths_smtx
    else:
        paths = [
            p / (basename(p) + ".mtx") for p in Path("dataset/suitesparse").glob("*")
        ]
        row_lengths = row_lengths_mtx

    result_dir = Path("result") / dataset
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    avg_row_len_step = 0.25
    avg_row_len = defaultdict(int)

    row_len_step = 32
    row_len = Counter()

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
        task = progress.add_task("Processing...", total=len(paths))
        completed = 0

        with ThreadPoolExecutor() as executor:
            futs = {executor.submit(row_lengths, p): p for p in paths}

            for fut in as_completed(futs):
                try:
                    lens = fut.result()

                    avg = float(np.mean(lens))
                    avg_row_len[floor(avg / avg_row_len_step) * avg_row_len_step] += 1

                    row_len = row_len + Counter((lens // row_len_step * row_len_step).tolist())

                    s = float(np.std(lens))
                    std[floor(s / std_step) * std_step] += 1

                    r = int(np.max(lens) - np.min(lens))
                    rng[int(r // rng_step * rng_step)] += 1

                    completed += 1
                    progress.update(
                        task, completed=completed, description=str(futs[fut])
                    )

                except Exception as e:
                    print(e, futs[fut])

    plot.bar(
        list(avg_row_len.keys()),
        list(avg_row_len.values()),
        align="edge",
        width=avg_row_len_step,
    )
    plot.xscale("log", base=2)
    plot.savefig(result_dir / "average_row_length.png")
    plot.cla()

    plot.bar(
        list(row_len.keys()), list(row_len.values()), align="edge", width=row_len_step
    )
    plot.xscale("log")
    plot.yscale("log")
    plot.savefig(result_dir / "row_length.png")
    plot.cla()

    plot.bar(list(std.keys()), list(std.values()), align="edge", width=std_step)
    plot.xscale("log")
    plot.savefig(result_dir / "std.png")
    plot.cla()

    plot.bar(list(rng.keys()), list(rng.values()), align="edge", width=rng_step)
    plot.xscale("log", base=2)
    plot.savefig(result_dir / "range.png")
    plot.cla()


if __name__ == "__main__":
    typer.run(main)
