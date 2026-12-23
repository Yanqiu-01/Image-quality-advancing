"""Run the selected 4x anime SR checkpoint on one image with low-memory tiling."""

import argparse
import io
import math
from pathlib import Path
import time


DEFAULT_TILE_SIZE = 384
DEFAULT_OVERLAP = 64
DEFAULT_CUDA_MEMORY_FRACTION = 0.4
DEFAULT_PRECISION = "auto"


def predict(model, tensor, self_ensemble=False):
    """Average eight restored orientations in the original image coordinates."""
    if not self_ensemble:
        return model(tensor)

    accumulated = None
    for rotation in range(4):
        rotated = tensor.rot90(rotation, dims=(-2, -1))
        for reflected in (False, True):
            transformed = rotated.flip(-1) if reflected else rotated
            restored = model(transformed.contiguous())
            if reflected:
                restored = restored.flip(-1)
            restored = restored.rot90(-rotation, dims=(-2, -1))
            if accumulated is None:
                accumulated = restored.clone()
            else:
                accumulated.add_(restored)
    return accumulated.div_(8)


class AnimeSRRunner:
    """Load one checkpoint and reuse it for successive images on one worker."""

    def __init__(
        self,
        checkpoint,
        *,
        tile_size=DEFAULT_TILE_SIZE,
        overlap=DEFAULT_OVERLAP,
        cuda_memory_fraction=DEFAULT_CUDA_MEMORY_FRACTION,
        self_ensemble=False,
        preview_size=None,
        precision=DEFAULT_PRECISION,
    ):
        if tile_size < 16 or tile_size % 16:
            raise ValueError("--tile-size must be a positive multiple of 16")
        if overlap < 0 or overlap >= tile_size or overlap % 16:
            raise ValueError("--overlap must be a nonnegative multiple of 16 smaller than tile size")

        import cv2
        import psutil
        import spandrel
        import torch

        self.checkpoint = Path(checkpoint)
        self.tile_size = tile_size
        self.overlap = overlap
        self.self_ensemble = self_ensemble
        self.preview_size = preview_size
        if precision not in {"auto", "float32", "float16"}:
            raise ValueError("--precision must be auto, float32, or float16")

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.precision = (
            "float16" if precision == "auto" and self.device.type == "cuda"
            else "float32" if precision == "auto"
            else precision
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(cuda_memory_fraction, self.device)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False

        self.model = spandrel.ModelLoader().load_from_file(self.checkpoint).to(self.device).eval()
        self.channels_last = self.device.type == "cuda" and self.precision == "float16"
        self._offloaded = False
        if self.channels_last:
            self.model.model.to(memory_format=torch.channels_last)

    def offload(self):
        if self.device.type != "cuda" or self._offloaded:
            return

        import torch

        self.model.to("cpu")
        torch.cuda.empty_cache()
        self._offloaded = True

    def run(self, input_path, output_path, progress=None):
        """Save one image and return its stats. Call progress(done, total) after each tile."""
        import numpy as np
        from PIL import Image, ImageOps
        import torch

        if self._offloaded:
            self.model.to(self.device)
            if self.channels_last:
                self.model.model.to(memory_format=torch.channels_last)
            self._offloaded = False

        input_path = Path(input_path)
        output_path = Path(output_path)
        with Image.open(input_path) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
            icc_profile = opened.info.get("icc_profile")
            pixels = np.asarray(source, dtype=np.uint8)

        height, width = pixels.shape[:2]
        output = np.empty((height * 4, width * 4, 3), dtype=np.uint8)
        started = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        rows = range(0, height, self.tile_size)
        columns = range(0, width, self.tile_size)
        total_tiles = len(rows) * len(columns)
        completed_tiles = 0
        with torch.inference_mode():
            for y0 in rows:
                y1 = min(y0 + self.tile_size, height)
                context_y0 = max(0, y0 - self.overlap)
                context_y1 = min(height, y1 + self.overlap)
                for x0 in columns:
                    x1 = min(x0 + self.tile_size, width)
                    context_x0 = max(0, x0 - self.overlap)
                    context_x1 = min(width, x1 + self.overlap)
                    patch = pixels[context_y0:context_y1, context_x0:context_x1]
                    tensor = torch.from_numpy(
                        patch.astype(np.float32).transpose(2, 0, 1).copy()
                    ).unsqueeze(0).to(self.device).div_(255)
                    if self.channels_last:
                        tensor = tensor.contiguous(memory_format=torch.channels_last)
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=self.device.type == "cuda" and self.precision == "float16",
                    ):
                        restored = predict(self.model, tensor, self.self_ensemble).float().clamp(0, 1)[0]
                    crop_top = (y0 - context_y0) * 4
                    crop_left = (x0 - context_x0) * 4
                    crop_bottom = crop_top + (y1 - y0) * 4
                    crop_right = crop_left + (x1 - x0) * 4
                    core = restored[:, crop_top:crop_bottom, crop_left:crop_right]
                    output[y0 * 4:y1 * 4, x0 * 4:x1 * 4] = (
                        core.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
                    )
                    completed_tiles += 1
                    if progress is not None:
                        progress(completed_tiles, total_tiles)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(output)
        del output
        image.save(output_path, icc_profile=icc_profile)
        result = {
            "checkpoint": str(self.checkpoint.resolve()),
            "input": str(input_path.resolve()),
            "output": str(output_path.resolve()),
            "input_size": [width, height],
            "output_size": [width * 4, height * 4],
            "tile_size": self.tile_size,
            "overlap": self.overlap,
            "precision": self.precision,
            "self_ensemble": self.self_ensemble,
            "device": str(self.device),
            "seconds": time.perf_counter() - started,
        }
        if self.device.type == "cuda":
            result["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        if self.preview_size and max(image.size) > self.preview_size:
            factor = math.ceil(max(image.size) / self.preview_size)
            with io.BytesIO() as buffer:
                image.reduce(factor).save(buffer, format="PNG", compress_level=1)
                result["preview_png"] = buffer.getvalue()
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--cuda-memory-fraction", type=float, default=DEFAULT_CUDA_MEMORY_FRACTION)
    parser.add_argument("--precision", choices=("auto", "float32", "float16"), default=DEFAULT_PRECISION)
    parser.add_argument("--self-ensemble", action="store_true")
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve() or (
        args.input.exists() and args.output.exists() and args.input.samefile(args.output)
    ):
        parser.error("Input and output must be different files")

    try:
        runner = AnimeSRRunner(
            args.checkpoint,
            tile_size=args.tile_size,
            overlap=args.overlap,
            cuda_memory_fraction=args.cuda_memory_fraction,
            self_ensemble=args.self_ensemble,
            precision=args.precision,
        )
    except ValueError as exc:
        parser.error(str(exc))

    result = runner.run(args.input, args.output)
    print(result, flush=True)


if __name__ == "__main__":
    main()
