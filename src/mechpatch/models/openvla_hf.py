from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from mechpatch.models.base import VLAAdapter


@dataclass
class OpenVLAInputs:
    prompt: str
    image: Any


class OpenVLAHFAdapter(VLAAdapter):
    """HuggingFace OpenVLA adapter.

    Requires `openvla/openvla` model checkpoint and transformers with `trust_remote_code=True`.
    """

    def __init__(
        self,
        checkpoint: str,
        unnorm_key: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        load_in_8bit: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.unnorm_key = unnorm_key
        self.device = device
        self.dtype = dtype
        self.load_in_8bit = load_in_8bit

        torch_dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }.get(dtype, torch.bfloat16)

        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        else:
            model_kwargs["torch_dtype"] = torch_dtype

        self.processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(checkpoint, **model_kwargs)
        if not load_in_8bit:
            self.vla.to(device)
        self.vla.eval()
        self._hooks: dict[str, Callable[[Any], Any]] = {}

    def forward(self, observation: dict[str, Any], task: str) -> Any:
        prompt = observation["prompt"]
        image = observation["image"]
        inputs = self.processor(prompt, image, return_tensors="pt").to(self.device)
        for hook in self._hooks.values():
            inputs = hook(inputs)
        import torch

        with torch.inference_mode():
            action = self.vla.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)
        return action

    def decode_action(self, model_output: Any) -> dict[str, Any]:
        if hasattr(model_output, "detach"):
            model_output = model_output.detach().cpu().numpy()
        action = np.array(model_output).reshape(-1)
        return {"raw_action": action}

    def register_hook(self, name: str, fn: Callable[[Any], Any]) -> None:
        self._hooks[name] = fn

    def close(self) -> None:
        self._hooks.clear()
