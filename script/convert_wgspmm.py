from concurrent.futures import ProcessPoolExecutor, wait
import configparser
import ctypes
import os
from pathlib import Path
from typing import Literal

import numpy as np
import typer
from pydantic import BaseModel
from typing_extensions import Annotated


class ConfigModel(BaseModel):
    model_name: str
    head_num: int
    size_per_head: int
    inter_size: int
    max_pos_seq_len: int
    num_layer: int
    layernorm_eps: float
    layernorm_type: str
    activation_type: str
    has_post_decoder_layernorm: bool
    vocab_size: int
    start_id: int
    end_id: int
    weight_data_type: Literal["fp16", "fp32"]


weightNameList = [
    "model.layers.{}.attention.query_key_value.weight.{}.bin",
    "model.layers.{}.attention.dense.weight.{}.bin",
    "model.layers.{}.mlp.dense_h_to_4h.weight.{}.bin",
    "model.layers.{}.mlp.dense_4h_to_h.weight.{}.bin",
]

scalar_list = ["num_blocks", "compressed_len", "n_head", "n_reserve", "nnz_max", "rows", "split_k"]

def matrix_preprocess(matrix_path: Path, m: int, k: int, lib_path: Path, sparsity: float):
    matrix = np.fromfile(matrix_path, dtype=np.float16).reshape((m, k))

    matrix *= np.random.binomial(size=matrix.shape, n=1, p=(1-sparsity))
    real_sparsity = 1 - np.count_nonzero(matrix) / (m * k)
    print(f"{matrix_path} {m}x{k} {real_sparsity}")

    matrix.tofile(matrix_path)

    lib = ctypes.CDLL(str(lib_path))
    lib.wgspmm_preprocess.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.wgspmm_preprocess.restype = None
    lib.wgspmm_preprocess(bytes(matrix_path), m, k)


def main(
    input_dir: Annotated[Path, typer.Option("--input", "-i")],
    lib_path: Annotated[Path, typer.Option("--library", "-l")],
    gpus: Annotated[int, typer.Option("--gpus", "-g")],
    sparsity: Annotated[float, typer.Option("-s")],
):
    model_path = (input_dir / f"{gpus}-gpu").resolve()

    config = configparser.ConfigParser()
    config.read(model_path / "config.ini")
    sect = config.sections()[0]
    config = ConfigModel.model_validate(dict(config[sect]))

    hidden_size = config.head_num * config.size_per_head

    assert hidden_size % gpus == 0
    assert config.inter_size == hidden_size * 4

    M = [
        3 * hidden_size // gpus,
        hidden_size,
        hidden_size * 4 // gpus,
        hidden_size,
    ]
    K = [
        hidden_size,
        hidden_size // gpus,
        hidden_size,
        hidden_size * 4 // gpus,
    ]

    with ProcessPoolExecutor() as executor:
        futs = []
        for i in range(gpus):
            for j in range(config.num_layer):
                for k in range(len(weightNameList)):
                    matrix_path = model_path / weightNameList[k].format(j, i)
                    futs.append(
                        executor.submit(
                            matrix_preprocess, matrix_path, M[k], K[k], lib_path, sparsity
                        )
                    )
        wait(futs)

    out_size_list = [[] for _ in range(gpus)]

    for i in range(gpus):
        for j in range(config.num_layer):
            for k in range(len(weightNameList)):
                matrix_path = model_path / weightNameList[k].format(j, i)
                out_size_path = str(matrix_path)[:-4] + ".out_size.bin"
                print(out_size_path)
                if os.path.exists(out_size_path):
                    out_size = np.fromfile(out_size_path, dtype=np.int32)
                    assert out_size.shape[0] == 7
                    out_size_list[i].append(out_size)
                else:
                    out_size_list[i].append([0] * 7)
                    
    out_size_list = np.array(out_size_list)

    for i in range(gpus):
        for j in range(len(scalar_list)):
            out_size_list[i][:,j].tofile(model_path / f"{scalar_list[j]}.{i}.bin")

if __name__ == "__main__":
    typer.run(main)
