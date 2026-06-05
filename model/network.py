import time

import numpy as np
import torch

from model.base import Conv3x3, DownSample, ResNetBlock, UpSample
from model.entropy_model import SymmetricConditional


class Network(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.groups = self.cfg["groups"]

        self.xyz_embedding = torch.nn.Linear(3, cfg["ninp"], bias=False)
        self.refl_embedding = torch.nn.Embedding(cfg["nrefl"] + 1, cfg["ninp"], padding_idx=cfg["nrefl"])

        self.g_a = torch.nn.Sequential(
            ResNetBlock(cfg["ninp"], cfg["ninp"]),
            DownSample(cfg["ninp"], cfg["ninp"], ratio=4),
            ResNetBlock(cfg["ninp"], cfg["ninp"]),
            DownSample(cfg["ninp"], cfg["ninp"], ratio=4),
            ResNetBlock(cfg["ninp"], cfg["ninp"]),
            torch.nn.Linear(cfg["ninp"], cfg["nlatent"]),
        )

        self.g_s = torch.nn.Sequential(
            torch.nn.Linear(cfg["nlatent"], cfg["ninp"]),
            ResNetBlock(cfg["ninp"], cfg["ninp"]),
            UpSample(cfg["ninp"], cfg["ninp"], ratio=4),
            ResNetBlock(cfg["ninp"], cfg["ninp"]),
            UpSample(cfg["ninp"], cfg["ninp"], ratio=4),
            ResNetBlock(cfg["ninp"], cfg["ninp"]),
            torch.nn.Linear(cfg["ninp"], 1),
        )

        self.g_g = torch.nn.Sequential(
            ResNetBlock(cfg["ninp"], cfg["ninp"]),
            DownSample(cfg["ninp"], cfg["ninp"], ratio=4),
            ResNetBlock(cfg["ninp"], cfg["ninp"]),
            DownSample(cfg["ninp"], cfg["ninp"], ratio=4),
            ResNetBlock(cfg["ninp"], cfg["ninp"]),
            torch.nn.Linear(cfg["ninp"], cfg["ninp"]),
        )

        self.channel_context = torch.nn.ModuleList([
            torch.nn.Sequential(
                Conv3x3(sum(self.groups[:i]), cfg["ninp"]),
                torch.nn.GELU(),
                Conv3x3(cfg["ninp"], cfg["ninp"]),
                torch.nn.GELU(),
                Conv3x3(cfg["ninp"], self.groups[i] * 4),
            )
            for i in range(1, len(self.groups))
        ])

        self.params_prediction = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(cfg["ninp"] + (self.groups[i] * 4 if i > 0 else 0), cfg["ninp"] * 2),
                torch.nn.GELU(),
                torch.nn.Linear(cfg["ninp"] * 2, cfg["ninp"] * 2),
                torch.nn.GELU(),
                torch.nn.Linear(cfg["ninp"] * 2, self.groups[i] * 2),
            )
            for i in range(len(self.groups))
        ])

        self.symmetric_conditional = SymmetricConditional(cfg)


    def forward(self, src):
        xyz  = src[:, :, 0:3].float() / self.cfg["xyz_scale"]
        refl = src[:, :, 3].long()

        xyz_emb  = self.xyz_embedding(xyz)
        refl_emb = self.refl_embedding(refl)

        y = self.g_a(refl_emb)
        geo_ctx = self.g_g(xyz_emb)

        y_hat = self.symmetric_conditional._quantize(y, mode="noise")
        y_hat_slices = torch.split(y_hat, self.groups, dim=-1)

        means_slices = []
        scales_slices = []
        for i in range(len(self.groups)):
            if i == 0:
                ctx = geo_ctx
            else:
                channel_ctx = torch.cat(y_hat_slices[:i], dim=-1)
                channel_ctx = self.channel_context[i - 1](channel_ctx)
                ctx = torch.cat([channel_ctx, geo_ctx], dim=-1)

            params = self.params_prediction[i](ctx)
            means_slice, scales_slice = params.chunk(2, dim=-1)
            scales_slice = torch.exp(scales_slice)

            means_slices.append(means_slice)
            scales_slices.append(scales_slice)

        means = torch.cat(means_slices, dim=-1)
        scales = torch.cat(scales_slices, dim=-1)

        y_likelihoods = self.symmetric_conditional._likelihood(y_hat, means, scales)

        x_hat = self.g_s(y_hat)

        return x_hat, y_likelihoods

    @torch.inference_mode()
    def compress(self, src):
        ent_time = 0
        net_time = 0

        torch.cuda.synchronize()
        start_time = time.time()

        xyz  = src[:, :, 0:3].float() / self.cfg["xyz_scale"]
        refl = src[:, :, 3].long()

        xyz_emb  = self.xyz_embedding(xyz)
        refl_emb = self.refl_embedding(refl)

        y = self.g_a(refl_emb)
        geo_ctx = self.g_g(xyz_emb)

        y_hat_slices = []
        means_slices = []
        scales_slices = []

        min_v_slices = []
        max_v_slices = []
        strings_slices = []

        y_slices = torch.split(y, self.groups, dim=-1)

        torch.cuda.synchronize()
        net_time += time.time() - start_time

        for i in range(len(self.groups)):
            torch.cuda.synchronize()
            start_time = time.time()

            if i == 0:
                ctx = geo_ctx
            else:
                channel_ctx = torch.cat(y_hat_slices[:i], dim=-1)
                channel_ctx = self.channel_context[i - 1](channel_ctx)
                ctx = torch.cat([channel_ctx, geo_ctx], dim=-1)

            params = self.params_prediction[i](ctx)
            means_slice, scales_slice = params.chunk(2, dim=-1)
            scales_slice = torch.exp(scales_slice)

            means_slices.append(means_slice)
            scales_slices.append(scales_slice)

            torch.cuda.synchronize()
            net_time += time.time() - start_time

            torch.cuda.synchronize()
            start_time = time.time()

            y_hat_slice, strings, min_v, max_v = self.symmetric_conditional.compress(y_slices[i], means_slices[i], scales_slices[i])

            y_hat_slices.append(y_hat_slice)

            min_v_slices.append(min_v)
            max_v_slices.append(max_v)
            strings_slices.append(strings)

            torch.cuda.synchronize()
            ent_time += time.time() - start_time

        return {
            "min_v_slices": min_v_slices,
            "max_v_slices": max_v_slices,
            "strings_slices": strings_slices,
            "net_time": net_time,
            "ent_time": ent_time,
        }

    @torch.inference_mode()
    def decompress(self, src, input, debug=False):
        xyz = src[:, :, 0:3].float() / self.cfg["xyz_scale"]

        xyz_emb  = self.xyz_embedding(xyz)

        geo_ctx = self.g_g(xyz_emb)

        y_hat_slices = []
        for i in range(len(self.groups)):
            if i == 0:
                ctx = geo_ctx
            else:
                channel_ctx = torch.cat(y_hat_slices[:i], dim=-1)
                channel_ctx = self.channel_context[i - 1](channel_ctx)
                ctx = torch.cat([channel_ctx, geo_ctx], dim=-1)

            params = self.params_prediction[i](ctx)
            means_slice, scales_slice = params.chunk(2, dim=-1)
            scales_slice = torch.exp(scales_slice)

            min_v = input["min_v_slices"][i]
            max_v = input["max_v_slices"][i]
            strings = input["strings_slices"][i]

            y_hat_slice = self.symmetric_conditional.decompress(strings, means_slice, scales_slice, min_v, max_v)

            y_hat_slices.append(y_hat_slice)

        y_hat = torch.cat(y_hat_slices, dim=-1)

        x_hat = self.g_s(y_hat)

        return x_hat
