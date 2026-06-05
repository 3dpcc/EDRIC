import glob
import os

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from model.model import Model
from utils.io_utils import read_bin_kitti, read_ply_ascii, write_ply_ascii
from utils.serial.hilbert import hilbert_encode
from utils.serial.z_order import z_order_encode

torch.set_float32_matmul_precision("medium")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def process(input_f):
    seq = input_f.split("/")[-2]
    basename = os.path.basename(input_f)

    ref_f = f"data/ford/test/Ford_{seq}_q_1mm/{basename}"

    cmd = f"./extension/pc_error_d --fileA={ref_f} --fileB={input_f} --resolution=30000 --lidar"

    try:
        output = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT)

        d1_psnr = float(str(output).split("mseF,PSNR (p2point):")[1].split("\\n")[0])
        r_psnr = float(str(output).split("r,PSNR   F         :")[1].split("\\n")[0])
    except:
        print("!!!Error!!!", cmd)
        d1_psnr, r_psnr = -1, -1

    return np.array([input_f, d1_psnr, r_psnr])

def load_point_cloud(path, data_type):
    match data_type:
        case "kitti":
            coords, refl = read_bin_kitti(path, dtype=np.int32)
        case "ford":
            coords, refl = read_ply_ascii(path, dtype=np.float32)
        case _:
            raise ValueError(f"Invalid type: {data_type}")

    nodes = np.concatenate([coords, refl], axis=-1).astype(np.int32)
    nodes = torch.from_numpy(nodes).to(device)

    return nodes

def prepare_ctx(nodes, win_sz, serial_type):
    coords = nodes[:, 0:3]

    match serial_type:
        case "hilbert":
            code = hilbert_encode(coords + 131072)
            order = torch.argsort(code, dim=0)
        case "z_order":
            code = z_order_encode(coords + 131072)
            order = torch.argsort(code, dim=0)
        case "hilbert_trans":
            code = hilbert_encode((coords + 131072)[:, [1, 0, 2]].contiguous())
            order = torch.argsort(code, dim=0)
        case "z_order_trans":
            code = z_order_encode((coords + 131072)[:, [1, 0, 2]].contiguous())
            order = torch.argsort(code, dim=0)
        case _:
            raise ValueError(f"Unknown serial type: {serial_type}")

    nodes = nodes[order]

    if len(nodes) % win_sz != 0:
        pad_len = win_sz - len(nodes) % win_sz
        pad = torch.zeros_like(nodes[:pad_len])
        pad[:, -1] = cfg["nrefl"]
        nodes = torch.cat([nodes, pad], dim=0)

    nodes = nodes.reshape(1, -1, 4)

    return nodes, len(coords)

def main(model, point_path, win_sz, out_dir, data_type, serial_type):
    nodes = load_point_cloud(point_path, data_type)

    # ==========
    # = encode =
    # ==========
    torch.cuda.synchronize()
    start_enc_time = time.time()

    torch.cuda.synchronize()
    start_time = time.time()
    ctx, pt_num = prepare_ctx(nodes, win_sz, serial_type)
    torch.cuda.synchronize()
    ctx_time = time.time() - start_time

    output = model.network.compress(ctx)

    torch.cuda.synchronize()
    enc_time = time.time() - start_enc_time

    bits = 0
    for i in range(len(cfg["groups"])):
        with open(f"./tmp/strings_{i}.bin", "wb") as f:
            min_v = output["min_v_slices"][i].cpu().numpy()
            max_v = output["max_v_slices"][i].cpu().numpy()
            strings = output["strings_slices"][i]

            f.write(min_v.tobytes())
            f.write(max_v.tobytes())
            f.write(strings)

            bits += (len(strings) + min_v.nbytes + max_v.nbytes) * 8

    # ==========
    # = decode =
    # ==========
    input = {
        "min_v_slices": [],
        "max_v_slices": [],
        "strings_slices": [],
    }
    for i in range(len(cfg["groups"])):
        with open(f"./tmp/strings_{i}.bin", "rb") as f:
            min_v = np.frombuffer(f.read(1 * 2), dtype=np.int16)
            max_v = np.frombuffer(f.read(1 * 2), dtype=np.int16)
            strings = f.read()

            input["min_v_slices"].append(min_v)
            input["max_v_slices"].append(max_v)
            input["strings_slices"].append(strings)

    torch.cuda.synchronize()
    start_time = time.time()

    x_hat = model.network.decompress(ctx, input)

    torch.cuda.synchronize()
    dec_time = time.time() - start_time

    x_geo = ctx[:, :, 0:3]
    x_hat = torch.clip(torch.round(x_hat * cfg["nrefl"]), 0, cfg["nrefl"])
    x_dec = torch.cat([x_geo, x_hat], dim=-1).squeeze(0)[:pt_num].cpu().numpy()

    out_path = os.path.join(out_dir, os.path.basename(point_path).replace(".bin", ".ply"))
    write_ply_ascii(out_path, x_dec[:, 0:3], x_dec[:, 3:4], dtype_coords="int32", dtype_feats="uint16")

    memory = torch.cuda.max_memory_allocated() / 1024.0 / 1024.0 / 1024.0

    net_time = output["net_time"]
    ent_time = output["ent_time"]

    return bits, pt_num, enc_time, dec_time, memory, ctx_time, net_time, ent_time

if __name__ == "__main__":
    import argparse
    import subprocess

    import yaml

    parser = argparse.ArgumentParser()

    parser.add_argument("--config",  type=str, default="ford")
    parser.add_argument("--out_dir", type=str, default="output")
    parser.add_argument("--tmp_dir", type=str, default="tmp")
    parser.add_argument("--win_sz", type=int, default=16)
    parser.add_argument("--serial_type", type=str, default="z_order")
    parser.add_argument("--logdir", type=str, default="results.csv")

    args = parser.parse_args()

    cfg = yaml.safe_load(open(f"./config/{args.config}.yaml", "r"))

    model = Model(cfg).cuda().eval()

    model_paths = ["./ckpts/ford/lmb.ckpt"]

    first = True
    for model_path in model_paths:
        print("-" * 32)
        print(model_path)
        print("-" * 32)
        os.system(f"rm -rf {args.out_dir}")
        os.system(f"rm -rf {args.tmp_dir}")

        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(args.tmp_dir, exist_ok=True)

        model.load_pretrained(model_path)

        total_bits = 0
        total_nums = 0

        total_avg = 0

        total_memory = []
        total_enc_time = []
        total_dec_time = []

        sequences = ["02", "03"]

        total_ctx_time = []
        total_net_time = []
        total_ent_time = []

        for seq in sequences:
            point_path = sorted(glob.glob(f"data/ford/test/Ford_{seq}_q_1mm/*.ply", recursive=True))

            out_dir = os.path.join(args.out_dir, seq)
            os.makedirs(out_dir, exist_ok=True)

            for idx, path in enumerate(tqdm(point_path)):
                new_row = {"filedir": path}

                bits, pt_nums, enc_time, dec_time, memory, ctx_time, net_time, ent_time = main(model, path, args.win_sz, out_dir, data_type="ford", serial_type=args.serial_type)

                new_row["bpp"] = bits / pt_nums
                new_row["bits"] = bits
                new_row["pt_nums"] = pt_nums

                results = pd.DataFrame([new_row])

                total_bits += bits
                total_nums += pt_nums

                total_memory.append(memory)
                total_enc_time.append(enc_time)
                total_dec_time.append(dec_time)

                total_ctx_time.append(ctx_time)
                total_net_time.append(net_time)
                total_ent_time.append(ent_time)

                torch.cuda.empty_cache()
                torch.cuda.empty_cache()
                torch.cuda.empty_cache()

        print(f"Total bits: {total_bits}, Total nums: {total_nums}, BPP: {total_bits / total_nums:.4f}")

        files = sorted(glob.glob("./output/**/*.ply", recursive=True))

        with Pool(8) as p:
            arr = list(tqdm(p.imap(process, files), total=len(files)))

        arr = np.array(arr)
        names, d1_PSNRs, r_PSNRs = arr[:, 0], arr[:, 1].astype(float), arr[:, 2].astype(float)

        print('Avg. D1 PSNR:', round(d1_PSNRs.mean(), 4))
        print('Avg. R PSNR:', round(r_PSNRs.mean(), 4))

        new_row = {
            "lmb": model_path.split("/")[3],
            "bpp": total_bits / total_nums,
            "R_PSNR": r_PSNRs.mean(),
            "enc_time": np.array(total_enc_time).mean(),
            "dec_time": np.array(total_dec_time).mean(),
            "memory": np.array(total_memory).mean(),
            "ctx_time": np.array(total_ctx_time).mean(),
            "net_time": np.array(total_net_time).mean(),
            "ent_time": np.array(total_ent_time).mean(),
        }

        results = pd.DataFrame([new_row])

        if first:
            results.to_csv(args.logdir, index=False)
            first = False
        else:
            results.to_csv(args.logdir, mode="a", header=False, index=False)
