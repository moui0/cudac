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
from scipy.sparse import coo_matrix


def row_lengths_mtx(file_path: PathLike):
    matrix = mmread(file_path).tocsc()  # type: ignore
    return np.diff(matrix.indptr)


def row_lengths_smtx(file_path: PathLike):
    with open(file_path, "r") as f:
        next(f)
        row_offset = np.fromstring(f.readline(), sep=" ", dtype=int)
        return row_offset[1:] - row_offset[:-1]


def row_lengths_npz(file_path: PathLike):
    data = np.load(file_path)
    src_li = data["src_li"]
    dst_li = data["dst_li"]
    nrows = data["num_nodes"]
    nnz = len(src_li)
    edge_index = np.stack([src_li, dst_li])
    val = np.array([1] * nnz)
    matrix = coo_matrix((val, edge_index), shape=(nrows, nrows)).tocsr()
    ptr = matrix.indptr
    return np.array([int(ptr[i + 1] - ptr[i]) for i in range(nrows)])


def main(
    dataset: Annotated[
        str, typer.Argument(click_type=click.Choice(["dlmc", "ssmc", "dtc"]))
    ],
):
    match dataset:
        case "dlmc":
            paths = [p for p in Path("dataset/dlmc").rglob("*.smtx")]
            row_lengths = row_lengths_smtx
        case "ssmc":
            paths = [
                p / (basename(p) + ".mtx")
                for p in Path("dataset/suitesparse").glob("*")
            ]
            row_lengths = row_lengths_mtx
        case "dtc":
            paths = [p for p in Path("dataset/dtc/origin").glob("*.npz")]
            row_lengths = row_lengths_npz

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

    cov_step = 0.25
    cov = defaultdict(int)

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

                    row_len = row_len + Counter(
                        (lens // row_len_step * row_len_step).tolist()
                    )

                    s = float(np.std(lens))
                    std[floor(s / std_step) * std_step] += 1

                    r = int(np.max(lens) - np.min(lens))
                    rng[int(r // rng_step * rng_step)] += 1

                    if avg != 0.0:
                        c = float(np.std(lens / avg))
                        cov[floor(c / cov_step) * cov_step] += 1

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
    plot.savefig(result_dir / "average_row_length.png", dpi=1000)
    plot.cla()

    plot.bar(
        list(row_len.keys()), list(row_len.values()), align="edge", width=row_len_step
    )
    plot.xscale("log")
    plot.yscale("log")
    plot.savefig(result_dir / "row_length.png", dpi=1000)
    plot.cla()

    plot.bar(list(std.keys()), list(std.values()), align="edge", width=std_step)
    plot.xscale("log")
    plot.savefig(result_dir / "std.png", dpi=1000)
    plot.cla()

    plot.bar(list(rng.keys()), list(rng.values()), align="edge", width=rng_step)
    plot.xscale("log", base=2)
    plot.savefig(result_dir / "range.png", dpi=1000)
    plot.cla()

    plot.bar(list(cov.keys()), list(cov.values()), align="edge", width=cov_step)
    plot.xscale("log", base=2)
    plot.savefig(result_dir / "cov.png", dpi=1000)
    plot.cla()


if __name__ == "__main__":
    typer.run(main)
