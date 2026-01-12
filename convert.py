import configparser
from enum import Enum
import os
from pathlib import Path
import numpy as np
from pydantic import BaseModel
import torch
from typing_extensions import Annotated, Literal
import typer

from transformers.models.auto.modeling_auto import AutoModelForCausalLM


class DataType(str, Enum):
    fp32 = "fp32"
    fp16 = "fp16"


class SpmmMethod(str, Enum):
    flashllm = "flashllm"
    spinfer = "spinfer"
    wgspmm = "wgspmm"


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
    has_post_decoder_layernorm: int
    vocab_size: int
    start_id: int
    end_id: int
    weight_data_type: Literal["fp16", "fp32"]


huggingface_model_name_pattern = [
    "self_attn_layer_norm.bias",
    "self_attn_layer_norm.weight",
    "self_attn.qkv_proj.bias",
    "self_attn.qkv_proj.weight",
    "self_attn.out_proj.bias",
    "self_attn.out_proj.weight",
    "final_layer_norm.bias",
    "final_layer_norm.weight",
    "fc1.bias",
    "fc1.weight",
    "fc2.bias",
    "fc2.weight",
]

ft_model_name_pattern = [
    "input_layernorm.bias",
    "input_layernorm.weight",
    "attention.query_key_value.bias",
    "attention.query_key_value.weight",
    "attention.dense.bias",
    "attention.dense.weight",
    "post_attention_layernorm.bias",
    "post_attention_layernorm.weight",
    "mlp.dense_h_to_4h.bias",
    "mlp.dense_h_to_4h.weight",
    "mlp.dense_4h_to_h.bias",
    "mlp.dense_4h_to_h.weight",
]

def fuse_qkv_weight(q, k, v):
    return torch.cat([q, k, v], dim=-1)

def main(
    input_dir: Annotated[Path, typer.Option("-i")],
    output_dir: Annotated[Path, typer.Option("-o")],
    lib_path: Annotated[Path, typer.Option("-l")],
    method: Annotated[SpmmMethod, typer.Option("-m")],
    gpus: Annotated[int, typer.Option("-g")],
    sparsity: Annotated[float, typer.Option("-s")] = 0.5,
):
    data_type = np.float16

    output_dir = output_dir / f"{gpus}-gpu" / method.name
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        input_dir, torch_dtype=torch.float16, low_cpu_mem_usage=True
    )
    hf_config = vars(model.config)
    layer_names = [name for name, param in model.named_parameters()]

    config = ConfigModel(
        model_name="opt"
        if hf_config["_name_or_path"] == ""
        else hf_config["_name_or_path"],
        head_num=hf_config["num_attention_heads"],
        size_per_head=hf_config["hidden_size"] // hf_config["num_attention_heads"],
        inter_size=hf_config["ffn_dim"],
        max_pos_seq_len=hf_config["max_position_embeddings"],
        num_layer=hf_config["num_hidden_layers"],
        layernorm_eps=1e-5,
        layernorm_type="pre_layernorm"
        if hf_config["do_layer_norm_before"]
        else "post_layernorm",
        activation_type="Relu",
        has_post_decoder_layernorm="model.decoder.final_layer_norm.bias" in layer_names,
        vocab_size=hf_config["vocab_size"],
        start_id=hf_config["bos_token_id"],
        end_id=hf_config["eos_token_id"],
        weight_data_type="fp16",
    )
    with open(output_dir / "config.ini", "w") as fp:
        cp = configparser.ConfigParser()
        cp["gpt"] = config.model_dump()
        cp.write(fp)

    ####################################################################################
    # Stage-1: small matrix
    model_named_parameters_iter =  model.named_parameters()
    model_named_parameters = dict()
    for name, param in model_named_parameters_iter:
        if name.find("embed") != -1:
            model_named_parameters[name] = param
        elif name.find("project_in") != -1:
            model_named_parameters[name] = param.permute(1, 0)
        elif name.find("project_out") != -1:
            model_named_parameters[name] = param
        #######################################################
        # Haojun: Skipping copying big matrix into the dict
        # Remember to: model_named_parameters[name] = param.permute(1, 0) afterwards
        elif name.find("self_attn.q_proj.weight") != -1:
            continue
        elif name.find("self_attn.k_proj.weight") != -1:
            continue
        elif name.find("self_attn.v_proj.weight") != -1:
            continue
        elif name.find("self_attn.out_proj.weight") != -1:
            continue        
        elif name.find("fc1.weight") != -1:
            continue
        elif name.find("fc2.weight") != -1:
            continue            
        #######################################################
        else:
            model_named_parameters[name] = param.permute(1, 0) if len(param.shape) == 2 else param
    # QKV matrix merging: only bias
    for l in range(config.num_layer):
        q_bias = model_named_parameters[f'model.decoder.layers.{l}.self_attn.q_proj.bias']
        k_bias = model_named_parameters[f'model.decoder.layers.{l}.self_attn.k_proj.bias']
        v_bias = model_named_parameters[f'model.decoder.layers.{l}.self_attn.v_proj.bias']
        qkv_bias = fuse_qkv_weight(q_bias, k_bias, v_bias)
        model_named_parameters[f'model.decoder.layers.{l}.self_attn.qkv_proj.bias'] = qkv_bias
    #Reasons for the padding: https://github.com/huggingface/transformers/issues/20761
    padding_offset = 2 
    for name, param in model_named_parameters.items():
        if name == 'model.decoder.embed_positions.weight':
            param[padding_offset:,...].detach().cpu().numpy().astype(data_type).tofile(output_dir / "model.wpe.bin")
        elif name == 'model.decoder.embed_tokens.weight':
            if 'model.decoder.project_in.weight' in model_named_parameters.keys():
                project_in = model_named_parameters['model.decoder.project_in.weight']
                project_out = model_named_parameters['model.decoder.project_out.weight']
                torch.matmul(param, project_in).detach().cpu().numpy().astype(data_type).tofile(saved_dir + "model.wte.bin")
                torch.matmul(param, project_out).detach().cpu().numpy().astype(data_type).tofile(saved_dir + "model.lm_head.weight.bin")
            else:
                param.detach().cpu().numpy().astype(data_type).tofile(saved_dir + "model.wte.bin")
                param.detach().cpu().numpy().astype(data_type).tofile(saved_dir + "model.lm_head.weight.bin")
        elif name == 'model.decoder.final_layer_norm.weight':
            param.detach().cpu().numpy().astype(data_type).tofile(saved_dir + "model.final_layernorm.weight.bin")
        elif name == 'model.decoder.final_layer_norm.bias':
            param.detach().cpu().numpy().astype(data_type).tofile(saved_dir + "model.final_layernorm.bias.bin")
        elif name.find("project_in") != -1 or name.find("project_out") != -1:
            continue
        else:
            for i in range(len(huggingface_model_name_pattern)):
                if name.find(huggingface_model_name_pattern[i]) != -1:
                    new_name = name.replace("model.decoder.layers.", "layers.").replace(huggingface_model_name_pattern[i], ft_model_name_pattern[i])
                    split_and_convert_process(0, saved_dir, factor, new_name, args,
                                    param.detach().cpu().numpy().astype(data_type))
    ####################################################################################
    # Stage-2: big matrix
    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass
    torch.multiprocessing.set_sharing_strategy("file_system")
    pool = multiprocessing.Pool(args.processes)
    for l in range(num_layers):
        model_named_parameters_iter =  model.named_parameters()
        layer_parameters = dict()   
        for name, param in model_named_parameters_iter:
            # each iteration only deal with one layer to save CPU memory
            if name.find(f"model.decoder.layers.{l}.") != -1:   
                if name.find("self_attn.q_proj.weight") != -1:
                    layer_parameters[name] = param.permute(1, 0)
                if name.find("self_attn.k_proj.weight") != -1:
                    layer_parameters[name] = param.permute(1, 0)
                if name.find("self_attn.v_proj.weight") != -1:
                    layer_parameters[name] = param.permute(1, 0)
                if name.find("self_attn.out_proj.weight") != -1:
                    layer_parameters[name] = param.permute(1, 0)
                if name.find("fc1.weight") != -1:
                    layer_parameters[name] = param.permute(1, 0)
                if name.find("fc2.weight") != -1:
                    layer_parameters[name] = param.permute(1, 0)
        # merging QKV weight matrix, bias are already merged in stage-1
        #breakpoint()
        q_weight = layer_parameters[f'model.decoder.layers.{l}.self_attn.q_proj.weight']
        k_weight = layer_parameters[f'model.decoder.layers.{l}.self_attn.k_proj.weight']
        v_weight = layer_parameters[f'model.decoder.layers.{l}.self_attn.v_proj.weight']
        qkv_weight = fuse_qkv_weight(q_weight, k_weight, v_weight)
        layer_parameters[f'model.decoder.layers.{l}.self_attn.qkv_proj.weight'] = qkv_weight
        #
        for name, param in layer_parameters.items():
            for i in range(len(huggingface_model_name_pattern)):
                if name.find(huggingface_model_name_pattern[i]) != -1:
                    new_name = name.replace("model.decoder.layers.", "layers.").replace(huggingface_model_name_pattern[i], ft_model_name_pattern[i])
                    # As said before:
                    # Haojun: Skipping copying big matrix into the dict
                    pool.apply_async(split_and_convert_process, 
                                     args=(0, saved_dir, factor, new_name, args, 
                                           param.detach().cpu().numpy().astype(data_type),))
    pool.close()
    pool.join()




if __name__ == "__main__":
    typer.run(main)
