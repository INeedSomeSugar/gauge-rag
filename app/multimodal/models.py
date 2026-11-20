"""Local CLIP dual encoder and BLIP cross-attention matching head."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.multimodal.assets import verify_model


@dataclass(frozen=True)
class Runtime:
    device: str = "cpu"
    precision: str = "float32"
    threads: int = 4
    seed: int = 1911

    def configure(self) -> dict:
        import torch

        if self.device not in ("cpu", "gpu") or self.precision not in ("float16", "float32"):
            raise ValueError("Unsupported device or precision")
        if self.threads < 1:
            raise ValueError("CPU threads must be positive")
        if self.device == "cpu" and self.precision != "float32":
            raise ValueError("The CPU path requires float32")
        if self.device == "gpu" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch does not detect a usable GPU")
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        return {
            "device": self.torch_device,
            "precision": self.precision,
            "threads": self.threads,
            "seed": self.seed,
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "cuda": torch.version.cuda,
            "accelerator": torch.cuda.get_device_name() if self.device == "gpu" else None,
        }

    @property
    def torch_device(self) -> str:
        return "cuda" if self.device == "gpu" else "cpu"


def batched(items, size: int):
    if size < 1:
        raise ValueError("Batch size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


class _LocalModel:
    def __init__(self, root: Path, key: str, runtime: Runtime, model_class, processor_class):
        import PIL
        import torch
        import transformers
        from transformers import AutoTokenizer

        self.torch = torch
        self.device = runtime.torch_device
        self.dtype = getattr(torch, runtime.precision)
        runtime_info = runtime.configure()
        directory, asset = verify_model(root, key)
        self.image_processor = processor_class.from_pretrained(directory, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, use_fast=True
        )
        self.model, loading = model_class.from_pretrained(
            directory,
            local_files_only=True,
            use_safetensors=False,
            weights_only=True,
            dtype=self.dtype,
            output_loading_info=True,
        )
        if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
            raise ValueError(f"Incomplete checkpoint for {key}: {loading}")
        self.model.to(self.device).eval()
        self.info = {
            "repository": asset["repository"],
            "revision": asset["revision"],
            "weights_sha256": asset["files"]["pytorch_model.bin"]["sha256"],
            "tokenizer_files": {
                name: value["git_blob"]
                for name, value in asset["files"].items()
                if "git_blob" in value and name != "preprocessor_config.json"
            },
            "tokenizer_class": type(self.tokenizer).__name__,
            "image_processor_class": type(self.image_processor).__name__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "preprocessing": json.loads(
                (directory / "preprocessor_config.json").read_text(encoding="utf-8")
            ),
            "unused_checkpoint_keys": loading["unexpected_keys"],
            **runtime_info,
        }

    def _pixels(self, paths: list[Path]):
        from PIL import Image

        images = []
        try:
            for path in paths:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            processed = self.image_processor(images=images, return_tensors="pt")
            return processed.pixel_values.to(device=self.device, dtype=self.dtype)
        finally:
            for image in images:
                image.close()

    def _tokens(self, texts: list[str]):
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_tokens,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(self.device)


class ClipEncoder(_LocalModel):
    def __init__(self, root: Path, runtime: Runtime):
        from transformers import CLIPImageProcessor, CLIPModel

        super().__init__(root, "clip", runtime, CLIPModel, CLIPImageProcessor)
        self.dim = self.model.config.projection_dim
        self.max_tokens = self.model.config.text_config.max_position_embeddings
        self.info.update(
            dimension=self.dim,
            max_tokens=self.max_tokens,
            similarity="dot product of independently L2-normalized float32 projections",
        )

    def _normalize(self, features) -> np.ndarray:
        features = features.float()
        norms = features.norm(p=2, dim=-1, keepdim=True)
        return (features / norms).cpu().numpy()

    def encode_text(self, texts: list[str]) -> np.ndarray:
        with self.torch.inference_mode():
            return self._normalize(self.model.get_text_features(**self._tokens(texts)))

    def encode_image(self, paths: list[Path]) -> np.ndarray:
        with self.torch.inference_mode():
            return self._normalize(self.model.get_image_features(pixel_values=self._pixels(paths)))


class BlipMatcher(_LocalModel):
    def __init__(self, root: Path, runtime: Runtime):
        from transformers import BlipForImageTextRetrieval, BlipImageProcessor

        super().__init__(root, "blip", runtime, BlipForImageTextRetrieval, BlipImageProcessor)
        self.max_tokens = 35  # Salesforce retrieval evaluation text length.
        self.info.update(max_tokens=self.max_tokens, score="match logit minus non-match logit")

    def image_features(self, paths: list[Path]):
        with self.torch.inference_mode():
            return self.model.vision_model(pixel_values=self._pixels(paths)).last_hidden_state

    def gallery(self, paths: list[Path], batch_size: int):
        with self.torch.inference_mode():
            first, *remaining = batched(paths, batch_size)
            features = self.image_features(first)
            result = features.new_empty((len(paths), *features.shape[1:]))
            result[: len(first)] = features
            offset = len(first)
            for batch in remaining:
                result[offset : offset + len(batch)] = self.image_features(batch)
                offset += len(batch)
            if self.device == "cuda":
                self.torch.cuda.synchronize()
            return result

    def score(self, texts: list[str], image_features) -> np.ndarray:
        if len(texts) != len(image_features):
            raise ValueError("One vision sequence is required for each ITM input")
        with self.torch.inference_mode():
            tokens = self._tokens(texts)
            mask = self.torch.ones(
                image_features.shape[:-1], dtype=self.torch.long, device=self.device
            )
            hidden = self.model.text_encoder(
                **tokens,
                encoder_hidden_states=image_features,
                encoder_attention_mask=mask,
            ).last_hidden_state
            logits = self.model.itm_head(hidden[:, 0]).float()
            return (logits[:, 1] - logits[:, 0]).cpu().numpy()

    def forward_scores(self, texts: list[str], paths: list[Path]) -> np.ndarray:
        """Reference Transformers forward path used for the compatibility probe."""
        with self.torch.inference_mode():
            match = self.model(
                **self._tokens(texts), pixel_values=self._pixels(paths), use_itm_head=True
            ).itm_score.float()
            return (match[:, 1] - match[:, 0]).cpu().numpy()
