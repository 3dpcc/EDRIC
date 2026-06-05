import torch

from model.base import ste_round
from extension.torchac import torchac
from utils.metrics import convert_to_int_and_normalize, efficient_gpu_to_cpu

class SymmetricConditional(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg

    def _quantize(self, inputs, mode):
        match mode:
            case "noise":
                noise = torch.nn.init.uniform_(torch.zeros_like(inputs), -0.5, 0.5)
                return inputs + noise
            case "symbols":
                return ste_round(inputs)
            case _:
                raise ValueError(f"Unknown quantization mode: {mode}")

    def _likelihood(self, inputs, means, scales):
        m = torch.distributions.laplace.Laplace(means, scales)

        lower = m.cdf(inputs - 0.5)
        upper = m.cdf(inputs + 0.5)

        likelihood = upper - lower

        return likelihood

    def _get_cdf(self, means: torch.Tensor, scales: torch.Tensor, L):
        b, l, c = means.size()

        means = means.unsqueeze(-1).repeat(1, 1, 1, L)
        scales = scales.unsqueeze(-1).repeat(1, 1, 1, L).clamp(1e-10, 1e10)

        m = torch.distributions.laplace.Laplace(means, scales)

        flag = torch.arange(0, L, device=means.device).reshape(1, 1, 1, L).repeat((b, l, c, 1))
        cdf = m.cdf(flag + 0.5)

        spatial_dimensions = cdf.shape[:-1] + (1,)
        zeros = torch.zeros(spatial_dimensions, dtype=cdf.dtype, device=cdf.device)
        cdf_with_0 = torch.cat([zeros, cdf], dim=-1)
        cdf_with_0 = cdf_with_0.clamp(max=1.)

        return cdf_with_0

    def forward(self, inputs, means, scales, mode):
        outputs = self._quantize(inputs, mode)
        likelihood = self._likelihood(outputs, means, scales)

        return outputs, likelihood

    @torch.inference_mode()
    def compress(self, inputs, means, scales):
        values = self._quantize(inputs, mode="symbols").to(torch.int16)

        min_v = torch.min(values)
        max_v = torch.max(values)

        cdf = self._get_cdf(means - min_v, scales, L=max_v - min_v + 1)
        cdf_norm = convert_to_int_and_normalize(cdf, needs_normalization=True)
        cdf_norm = efficient_gpu_to_cpu(cdf_norm)

        symbols = values - min_v
        symbols = efficient_gpu_to_cpu(symbols)

        strings = torchac.encode_int16_normalized_cdf(cdf_norm, symbols, num_threads=self.cfg["num_thread"])

        return values.to(torch.float32), strings, min_v, max_v

    @torch.inference_mode()
    def decompress(self, strings, means, scales, min_v, max_v):
        min_v, max_v = min_v.item(), max_v.item()
        cdf = self._get_cdf(means - min_v, scales, L=max_v - min_v + 1)
        cdf_norm = convert_to_int_and_normalize(cdf, needs_normalization=True)
        cdf_norm = efficient_gpu_to_cpu(cdf_norm)

        symbols = torchac.decode_int16_normalized_cdf(cdf_norm, strings, num_threads=self.cfg["num_thread"])
        values = symbols + min_v

        return values.to(torch.float32).to(means.device)

