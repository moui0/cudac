from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
from typing import Dict, List, Literal, Self

import numpy as np
import typer
from pydantic import BaseModel, model_validator
from rich import print
from rich.table import Table

baseline = "CuSparse"


class Benchmark(BaseModel):
    name: str
    real_time: float
    time_unit: Literal["ns"]
    bytes_per_second: float
    path: str | None = None

    @model_validator(mode="after")
    def postprocess(self) -> Self:
        self.path = self.name.split(" ")[-1][:-12]
        self.name = self.name.split(" ")[0][1:-1]
        return self


def main(path: List[Path]):
    benchmarks: List[Benchmark] = []
    for p in path:
        with open(p) as f:
            data = json.load(f)
            benchmarks.extend([Benchmark.model_validate(bench) for bench in data["benchmarks"]])

    benchmarks.sort(key=lambda x: x.path)  # type: ignore

    table = Table(title="Speedup")
    table.add_column("Path", no_wrap=True)
    table.add_column("Kernel", no_wrap=True)
    table.add_column("Sppedup", no_wrap=True)

    speedups: Dict[str, List[float]] = defaultdict(list)
    for p, group in groupby(benchmarks, lambda x: x.path):
        result = {b.name: b.real_time for b in group}
        assert len(result) == len(path)

        result = {name: result[baseline] / real_time for name, real_time in result.items()}
        table.add_row(p, baseline, "1")
        for name, speedup in result.items():
            if name != baseline:
                table.add_row("", name, f"{speedup:.2f}")
                speedups[name].append(speedup)
        table.add_section()

    print(table)

    gmean = {
        name: round(float(np.exp(np.log(speedup).mean())), 2)
        for name, speedup in speedups.items()
    }
    mx = {name: round(max(speedup), 2) for name, speedup in speedups.items()}
    mn = {name: round(min(speedup), 2) for name, speedup in speedups.items()}
    print("GMean: ", gmean)
    print("Max: ", mx)
    print("Min: ", mn)


if __name__ == "__main__":
    typer.run(main)
