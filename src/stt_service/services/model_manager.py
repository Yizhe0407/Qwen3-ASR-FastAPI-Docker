import torch
import gc
import logging
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
from qwen_asr import Qwen3ASRModel
from ..core.config import settings
from ..core.logging_config import get_logger
from .subtitle_utils import format_srt_time, group_time_stamps

logger = get_logger("model_manager")

class QwenASRManager:
    def __init__(self):
        self.model: Optional[Qwen3ASRModel] = None
        self.current_model_id: Optional[str] = None
        self.current_device: Optional[str] = None

    def _resolve_model_path(self, model_id: str) -> Path:
        # Always resolve relative to MODEL_CACHE_PATH — never allow HF Hub downloads
        model_path = settings.MODEL_CACHE_PATH / model_id
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model '{model_id}' not found at {model_path}. "
                f"Available: {[p.name for p in settings.MODEL_CACHE_PATH.iterdir() if p.is_dir()]}"
            )
        return model_path

    async def load_model(self, params: Dict[str, Any]):
        # Unload existing to clear VRAM
        await self.unload_model()

        model_id = params.get("model_id")
        model_path = self._resolve_model_path(model_id)
        device = params.get("device", "cuda:0")
        dtype_str = params.get("dtype", "bf16")

        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        torch_dtype = dtype_map.get(dtype_str, torch.float32)

        use_aligner = params.get("use_aligner", True)
        aligner_path = settings.MODEL_CACHE_PATH / "Qwen3-ForcedAligner-0.6B" if use_aligner else None
        aligner_id = str(aligner_path) if (aligner_path and aligner_path.exists()) else None

        logger.info(f"Loading {model_id} from {model_path} on {device}")

        self.model = Qwen3ASRModel.from_pretrained(
            pretrained_model_name_or_path=str(model_path),
            device_map=device,
            torch_dtype=torch_dtype,
            attn_implementation=params.get("attn_implementation", "sdpa"),
            forced_aligner=aligner_id,
            forced_aligner_kwargs={
                "dtype": torch_dtype,
                "device_map": device,
                "attn_implementation": params.get("attn_implementation", "sdpa")
            } if aligner_id else None,
            max_inference_batch_size=params.get("max_inference_batch_size", 32),
            max_new_tokens=params.get("max_new_tokens", 512)
        )
        self.current_model_id = model_id
        self.current_device = device

    async def unload_model(self):
        if self.model:
            logger.warning(f"Unloading model {self.current_model_id} to free memory")
            self.model = None
            self.current_model_id = None
            self.current_device = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def transcribe(self, audio, language, hints, max_gap, max_chars, split_mode,
                  return_ts, max_new_tokens, batch_size):

        # DYNAMICALLY UPDATE ATTRIBUTES (From Qwen3ASRModel __init__)
        self.model.max_new_tokens = max_new_tokens
        self.model.max_inference_batch_size = batch_size

        # Determine if alignment is possible
        can_align = self.model.forced_aligner is not None
        do_align = return_ts and can_align

        if return_ts and not can_align:
            logger.warning("Subtitle timestamps requested but Aligner not loaded.")

        results = self.model.transcribe(
            audio=(audio, 16000),
            language=None if language == "auto" else language,
            context=hints if hints else None,
            return_time_stamps=do_align
        )

        res = results[0]
        output = {
            "text": res.text,
            "language": res.language,
            "duration": round(len(audio) / 16000, 2),
            "srt": None,
            "segments": []
        }

        if do_align and res.time_stamps:
            logger.debug("Applying linguistic subtitle grouping logic...")
            groups = group_time_stamps(res.time_stamps, max_gap, max_chars, split_mode)
            srt_lines = []
            for i, g in enumerate(groups, 1):
                srt_lines.append(f"{i}\n{format_srt_time(g['start'])} --> {format_srt_time(g['end'])}\n{g['text']}\n")
                g["index"] = i

            output["srt"] = "\n".join(srt_lines)
            output["segments"] = groups

        return output

qwen_manager = QwenASRManager()