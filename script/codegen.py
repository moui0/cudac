import itertools
import typer


end = " \\\n"

ident_ret = "ret"
ident_branch = "branch"
ident_val = "val"
ident_dt = "dt"


def macro_print(*args, **kwargs):
    kwargs["end"] = end
    print(*args, **kwargs)


def main(n_value: int, k: int, n_scaler: int):
    """
    for i in range(N):
        for j in range(X):
            ret[i] += val[j] * dt[col[j] * N + i]
    """

    ret_reg = 0
    branch_reg = n_scaler
    val_reg = branch_reg + 1
    dt_reg = val_reg + n_value

    branches = [
        col_comb
        for x in range(n_value, 0, -1)
        for col_comb in itertools.combinations([i for i in range(k)], x)
    ]

    macro_print(
        f"#define SPMM_BRANCH({ident_ret}, {ident_branch}, {ident_val}, {ident_dt})"
    )

    macro_print(
        '"compute_branch: .branchtargets',
        ", ".join([f"L{i}" for i in range(len(branches))]) + ';"',
    )
    macro_print(f'"brx.idx.uni %{branch_reg}, compute_branch;"')

    for label, col_comb in enumerate(branches):
        macro_print(f'"L{label}:" /* {col_comb} */')
        for i in range(n_scaler):
            for j, col in enumerate(col_comb):
                macro_print(
                    f'"fma.rn.f32 %{ret_reg + i}, %{val_reg + j}, %{dt_reg + col * n_scaler + i}, %{ret_reg + i};"'
                )
        macro_print('"bra.uni Exit;"')
    
    macro_print('"Exit:"')

    macro_print(
        ":"
        + f",{end}".join(
            [f'"+f"({ident_ret}[{i}]) /* {ret_reg + i} */' for i in range(n_scaler)]
        )
    )
    macro_print(":" + f'"r"({ident_branch}) /* {branch_reg} */,')
    for i in range(n_value):
        macro_print(f'"f"({ident_val}[{i}]) /* {val_reg + i} */,')
    macro_print(
        f",{end}".join(
            [f'"f"({ident_dt}[{i}]) /* {dt_reg + i} */' for i in range(k * n_scaler)]
        )
    )
    print(" ")


if __name__ == "__main__":
    typer.run(main)
