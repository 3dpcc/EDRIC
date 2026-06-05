import os

import numpy as np
import open3d as o3d
from plyfile import PlyData

def read_ply_o3d(filedir, dtype="float32"):
    plydata = PlyData.read(filedir)
    vertex = plydata['vertex']

    coords = np.array([vertex['x'], vertex['y'], vertex['z']]).T.astype(dtype)
    refls = vertex['reflectance'].reshape(-1, 1).astype(dtype)

    return coords, refls

def read_ply_ascii(filedir, dtype="float32"):
    files = open(filedir, "r")
    data = []

    for _, line in enumerate(files):
        wordslist = line.split(" ")
        try:
            line_values = []
            for _, v in enumerate(wordslist):
                if v == "\n":
                    continue
                line_values.append(float(v))
        except ValueError:
            continue
        data.append(line_values)

    data = np.asarray(data, dtype=dtype)

    coords = data[:, :3]
    refl = data[:, 3].reshape(-1, 1)

    return coords, refl

def read_bin(filedir, dtype="float32"):
    data = np.fromfile(filedir, dtype).reshape(-1, 4)
    coords = data[:, :3]
    refl = data[:, 3].reshape(-1, 1)

    return coords, refl

def read_coords(filedir, dtype="float32"):
    file_extension = filedir.split(".")[-1]
    match file_extension:
        case "ply":
            coords, refl = read_ply_ascii(filedir, dtype)
        case "bin":
            coords, refl = read_bin(filedir, dtype)
        case _:
            raise ValueError("Unknown file extension.")

    return coords, refl

def read_bin_kitti(filedir, dtype="float32"):
    data = np.fromfile(filedir, dtype).reshape(-1, 4)
    coords = data[:, :3]
    refl = data[:, 3].reshape(-1, 1)

    return coords, refl

def read_bin_nuscenes(filedir, dtype="float32"):
    data = np.fromfile(filedir, dtype).reshape(-1, 5)
    coords = data[:, :3]
    refl = data[:, 3].reshape(-1, 1)

    return coords, refl

def write_ply_ascii(filedir, coords, feats, dtype_coords="int32", dtype_feats="int32"):
    if os.path.exists(filedir):
        os.system("rm " + filedir)
    f = open(filedir, "a+")
    f.writelines(["ply\n", "format ascii 1.0\n"])
    f.write("element vertex " + str(coords.shape[0]) + "\n")
    f.writelines(["property float x\n", "property float y\n", "property float z\n"])
    if feats.shape[-1] == 3:
        f.writelines(
            ["property uchar red\n", "property uchar green\n", "property uchar blue\n"]
        )
    if feats.shape[-1] == 1:
        f.writelines(["property uint16 reflectance\n"])
    f.write("end_header\n")
    coords = coords.astype(dtype_coords)
    if feats.shape[-1] == 3:
        feats = np.clip(feats, 0, 255).astype(dtype_feats)
        for xyz, rgb in zip(coords, feats):
            f.writelines([str(xyz[0]), " ", str(xyz[1]), " ", str(xyz[2]), " ", str(rgb[0]), " ", str(rgb[1]), " ", str(rgb[2]), "\n", ])
    if feats.shape[-1] == 1:
        feats = feats.astype(dtype_feats)
        for xyz, r in zip(coords, feats):
            f.writelines([str(xyz[0]), " ", str(xyz[1]), " ", str(xyz[2]), " ", str(r[0]), "\n"])
    f.close()

    return
