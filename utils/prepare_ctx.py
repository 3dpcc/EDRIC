import time
import numpy as np
import torch

from utils.io_utils import read_bin_kitti, read_bin_nuscenes, read_ply_ascii
from utils.serial.hilbert import hilbert_encode
from utils.serial.z_order import z_order_encode

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_padding_nodes(length, type="kitti"):
    pad_nodes = np.zeros((length, 4), dtype=np.int32)

    match type:
        case "kitti":
            pad_nodes[:, -1] = 100
        case "ford":
            pad_nodes[:, -1] = 255
        case "nuscenes":
            pad_nodes[:, -1] = 256
        case _:
            raise ValueError(f"Invalid type: {type}")

    return pad_nodes

def prepare_ctx(path, win_sz, data_type, serial_type):
    torch.cuda.synchronize()
    start = time.time()
    match data_type:
        case "kitti":
            coords, refl = read_bin_kitti(path, dtype=np.int32)
        case "ford":
            coords, refl = read_ply_ascii(path, dtype=np.float32)
        case "nuscenes":
            coords, refl = read_bin_nuscenes(path, dtype=np.float32)

            coords = np.round(coords / 0.001)
            coords, idx = np.unique(coords, axis=0, return_index=True)
            refl = refl[idx]
        case _:
            raise ValueError(f"Invalid type: {data_type}")

    nodes = np.concatenate([coords, refl], axis=-1).astype(np.int32)

    coords = torch.from_numpy(coords).to(device)
    match serial_type:
        case "hilbert":
            code = hilbert_encode(coords + 131072).cpu().numpy()
            order = np.argsort(code, axis=0)
        case "morton" | "z_order":
            code = z_order_encode(coords + 131072).cpu().numpy()
            order = np.argsort(code, axis=0)
        case _:
            raise ValueError(f"Unknown serial type: {serial_type}")

    nodes = nodes[order]

    idx = np.ones_like(nodes[:, 0], dtype=bool)

    if len(nodes) % win_sz != 0:
        pad_len = win_sz - len(nodes) % win_sz
        pad_nodes = generate_padding_nodes(pad_len, data_type)
        nodes = np.concatenate([nodes, pad_nodes], axis=0)
        idx = np.concatenate([idx, np.zeros(pad_len, dtype=bool)], axis=0)

    nodes = nodes.reshape(1, -1, 4)
    idx = idx.reshape(1, -1)

    torch.cuda.synchronize()
    print(f"Read data time: {time.time() - start:.4f} seconds")
    return nodes, idx, len(coords)
