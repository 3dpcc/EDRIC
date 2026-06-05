# EDRIC: Embracing 1D Autoencoder for Real-Time Lossy LiDAR Reflectance Compression

Source code for the paper **EDRIC: Embracing 1D Autoencoder for Real-Time Lossy LiDAR Reflectance Compression**.

EDRIC serializes LiDAR point clouds into 1D sequences, then compresses with 1D autoencoder and a learned entropy model, reaching real-time encode/decode while staying competitive in rate–distortion.

## Requirements

- Python ≥ 3.10
- PyTorch (CUDA)
- `lightning`, `numpy`, `pandas`, `pyyaml`, `tqdm`

```bash
pip install torch lightning numpy pandas pyyaml tqdm
```

`extension/pc_error_d` is the MPEG `pc_error` binary used to compute D1 / reflectance PSNR. Make it executable:

```bash
chmod +x extension/pc_error_d
```

## Layout

```
config/        per-dataset configs
model/         network, entropy model
utils/         I/O, metrics, serialization
extension/     pc_error + torchac backend
test.py        evaluation
```

## Data & Checkpoints

Place the test split under `data/` and the pretrained weights under `ckpts/`, e.g. for Ford:

```
data/ford/test/*.ply
ckpts/ford/lmb.ckpt
```

KITTI / nuScenes scans are read as `.bin`; Ford / QNX as `.ply`.

## Evaluation

```bash
python test.py --config ford --serial_type z_order
```
