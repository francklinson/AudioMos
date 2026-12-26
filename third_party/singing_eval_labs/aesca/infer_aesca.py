# Copyright (c) 2026 CyberAgent, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ------------------------------------------------------------------------
# This file incorporates material from the following third-party source:
#
# 1. audiobox-aesthetics (facebookresearch)
#    https://github.com/facebookresearch/audiobox-aesthetics
#    Licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0)
#    © Meta Platforms, Inc. and affiliates.
#
#    Attribution required by CC-BY 4.0:
#    - Original author: Meta Platforms, Inc.
#    - Source: https://github.com/facebookresearch/audiobox-aesthetics
#    - License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
#    - Changes were made by CyberAgent, Inc. (2026)
#
# Modifications and additions to the original code are
# © 2026 CyberAgent, Inc. and released under the Apache License, Version 2.0.
# ------------------------------------------------------------------------

import argparse
import json
import logging
import os
import re
import warnings
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio
from tqdm import tqdm

from model.aes import Normalize
from model.extended_aes import ExtendedAesModel

warnings.filterwarnings("ignore", category=FutureWarning)

# Create module-level logger instead of configuring root logger
logger = logging.getLogger(__name__)

# STRUCT
Batch = dict[str, Any]

# CONST
AXES_NAME = ["CE", "CU", "PC", "PQ"]


def read_wav(meta: Batch) -> tuple[torch.Tensor, int]:
    path = meta["data_path"]  # fixed: "path" to "data_path"

    if "start_time" in meta:
        start = meta["start_time"]
        end = meta["end_time"]
        sr = torchaudio.info(path).sample_rate
        wav, _ = torchaudio.load(
            path, frame_offset=start * sr, num_frames=(end - start) * sr
        )
    else:
        wav, sr = torchaudio.load(path)

    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)

    return wav, sr


def make_inference_batch(
    input_wavs: list[torch.Tensor],
    hop_size: int = 10,
    window_size: int = 10,
    sample_rate: int = 16000,
    pad_zero: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float], list[int]]:
    wavs = []
    masks = []
    weights = []
    bids = []
    offset = hop_size * sample_rate
    winlen = window_size * sample_rate
    for bid, wav in enumerate(input_wavs):
        for ii in range(0, wav.shape[-1], offset):
            wav_ii = wav[..., ii : ii + winlen]
            wav_ii_len = wav_ii.shape[-1]
            if wav_ii_len < winlen and pad_zero:
                wav_ii = F.pad(wav_ii, (0, winlen - wav_ii_len))
            mask_ii = torch.zeros_like(wav_ii, dtype=torch.bool)
            mask_ii[:, 0:wav_ii_len] = True
            wavs.append(wav_ii)
            masks.append(mask_ii)
            weights.append(wav_ii_len / winlen)
            bids.append(bid)
    return wavs, masks, weights, bids


@dataclass
class ExtendAesPredictor:
    checkpoint_pth: str | None
    precision: str = "bf16"
    batch_size: int = 1
    data_col: str = "data_path"
    sample_rate: int = 16000  # const

    def __post_init__(self):
        self.setup_model()

    def setup_model(self) -> None:
        # Determine device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.checkpoint_pth is not None:
            logger.info("Loading model from checkpoint...")
            ckpt = torch.load(
                self.checkpoint_pth, map_location=self.device, weights_only=False
            )

            # Initialize the model
            self.model = ExtendedAesModel(
                base_model_name="pretrained/base",
                project_name=self.checkpoint_pth,
            )

            # Remove "module." prefix if the checkpoint was saved with DataParallel
            state_dict = {
                re.sub("^module\.", "", k): v for k, v in ckpt["state_dict"].items()
            }
            self.model.load_state_dict(state_dict)

            # Load target transform if available
            if "target_transform" in ckpt:
                self.target_transform = {
                    axis: Normalize(
                        mean=ckpt["target_transform"][axis]["mean"],
                        std=ckpt["target_transform"][axis]["std"],
                    )
                    for axis in AXES_NAME
                }
            else:
                logger.warning(
                    "No target transform found in the checkpoint. Using default normalization."
                )
                self.target_transform = {
                    axis: Normalize(mean=0.0, std=1.0) for axis in AXES_NAME
                }
        else:
            raise ValueError("Checkpoint path is not provided.")

        self.model.to(self.device)
        self.model.eval()

    def audio_resample_mono(self, data_list: list[Batch]) -> list[torch.Tensor]:
        wavs = []
        for _idx, item in enumerate(data_list):
            if isinstance(item[self.data_col], str):
                wav, sr = read_wav(item)
            else:
                wav = item[self.data_col]
                sr = item["sample_rate"]

            wav = torchaudio.functional.resample(
                wav,
                orig_freq=sr,
                new_freq=self.sample_rate,
            )
            wav = wav.mean(dim=0, keepdim=True)
            wavs.append(wav)
        return wavs

    def forward(self, batch: list[Batch]) -> list[dict[str, float]]:
        with torch.inference_mode():
            bsz = len(batch)
            wavs = self.audio_resample_mono(batch)
            wavs, masks, weights, bids = make_inference_batch(
                wavs,
                10,
                10,
                sample_rate=self.sample_rate,
            )

            # collate
            wavs = torch.stack(wavs).to(self.device)
            masks = torch.stack(masks).to(self.device)
            weights = torch.tensor(weights).to(self.device)
            bids = torch.tensor(bids).to(self.device)

            assert wavs.shape[0] == masks.shape[0] == weights.shape[0] == bids.shape[0]
            preds_all = self.model({"wav": wavs, "mask": masks})
            all_result = {}
            for axis in AXES_NAME:
                preds = self.target_transform[axis].inverse(preds_all[axis])
                weighted_preds = []
                for bii in range(bsz):
                    weights_bii = weights[bids == bii]
                    weighted_preds.append(
                        (
                            (preds[bids == bii] * weights_bii).sum() / weights_bii.sum()
                        ).item()
                    )
                all_result[axis] = weighted_preds
            # re-arrange result
            all_rows = [
                dict(zip(all_result.keys(), vv, strict=True))
                for vv in zip(*all_result.values(), strict=True)
            ]
            return all_rows


def load_dataset(
    path: str, start: int | None = None, end: int | None = None
) -> list[Batch]:
    metadata = []
    with open(path) as fr:
        for ii, fi in enumerate(fr):
            # Set default behavior if start or end is None
            if (start is None or ii >= start) and (end is None or ii < end):
                fi = json.loads(fi)
                # Check if the file exists and store the result
                fi["file_exists"] = os.path.exists(fi["data_path"])
                metadata.append(fi)
    return metadata


def initialize_predictor(ckpt: str | None = None) -> ExtendAesPredictor:
    model_predictor = ExtendAesPredictor(
        checkpoint_pth=ckpt, data_col="data_path"
    )
    return model_predictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on AES model.")
    parser.add_argument("--input", required=True, help="Path to the input JSONL file.")
    parser.add_argument(
        "--ckpt", required=True, default=None, help="Path to the model checkpoint."
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Batch size for inference."
    )
    parser.add_argument(
        "--project-name", required=True, help="Project name for saving the output."
    )
    parser.add_argument(
        "--output", required=True, help="Path to save the output JSONL file."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Initialize predictor
    predictor = initialize_predictor(args.ckpt)

    # Load input data
    metadata = load_dataset(args.input)

    # Perform inference
    outputs = []
    for ii in tqdm(range(0, len(metadata), args.batch_size)):
        batch = metadata[ii : ii + args.batch_size]

        # Check for file existence
        valid_batch = [item for item in batch if item["file_exists"]]
        invalid_batch = [item for item in batch if not item["file_exists"]]

        # Inference on valid files
        if valid_batch:
            output = predictor.forward(valid_batch)
            for item, result in zip(valid_batch, output, strict=True):
                reordered_result = {
                    "sample_id": item["sample_id"],
                    "data_path": item["data_path"],
                    "model": f"KAN #{args.project_name}",  # KAN #{1..4}
                    "file_exists": True,
                    "PQ": result.get("PQ", 0.0),
                    "PC": result.get("PC", 0.0),
                    "CE": result.get("CE", 0.0),
                    "CU": result.get("CU", 0.0),
                }
                outputs.append(reordered_result)

        # Handle invalid files by assigning zero scores if the input list has missing files.
        for item in invalid_batch:
            random_output = {
                "sample_id": item["sample_id"],
                "data_path": item["data_path"],
                "model": f"KAN #{args.project_name}",  # KAN #{1..4}
                "file_exists": False,
                "PQ": 0.0,
                "PC": 0.0,
                "CE": 0.0,
                "CU": 0.0,
            }
            outputs.append(random_output)

    # Save outputs to file
    with open(args.output, "w") as fw:
        for row in outputs:
            fw.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
