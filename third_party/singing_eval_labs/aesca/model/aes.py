# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
from dataclasses import dataclass

import torch
from huggingface_hub import PyTorchModelHubMixin
from torch import nn

from .utils import create_mlp_block
from .wavlm import WavLM, WavLMConfig

logger = logging.getLogger(__name__)


DEFAULT_AUDIO_CFG = WavLMConfig(
    {
        "extractor_mode": "default",
        "encoder_layers": 12,
        "encoder_embed_dim": 768,
        "encoder_ffn_embed_dim": 3072,
        "encoder_attention_heads": 12,
        "activation_fn": "gelu",
        "dropout": 0.1,
        "attention_dropout": 0.1,
        "activation_dropout": 0.0,
        "encoder_layerdrop": 0.05,
        "dropout_input": 0.1,
        "dropout_features": 0.1,
        "layer_norm_first": False,
        "conv_feature_layers": "[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2",
        "conv_bias": False,
        "feature_grad_mult": 0.1,
        "mask_length": 10,
        "mask_prob": 0.8,
        "mask_selection": "static",
        "mask_other": 0.0,
        "no_mask_overlap": False,
        "mask_min_space": 1,
        "mask_channel_length": 10,
        "mask_channel_prob": 0.0,
        "mask_channel_selection": "static",
        "mask_channel_other": 0.0,
        "no_mask_channel_overlap": False,
        "mask_channel_min_space": 1,
        "conv_pos": 128,
        "conv_pos_groups": 16,
        "relative_position_embedding": True,
        "num_buckets": 320,
        "max_distance": 800,
        "gru_rel_pos": True,
        "normalize": False,
    }
)


@dataclass(eq=False)
class Normalize:
    mean: float
    std: float

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean


AXES_NAME = ["CE", "CU", "PC", "PQ"]


@dataclass(eq=False)
class AesMultiOutput(  # type: ignore[call-arg]
    nn.Module,
    PyTorchModelHubMixin,
    repo_url="https://github.com/facebookresearch/audiobox-aesthetics",
    pipeline_tag="audio-classification",
    license="cc-by-4.0",
):
    # Model configuration parameters
    proj_num_layer: int = 1  # Number of layers in the projection MLP
    proj_ln: bool = False  # Whether to use LayerNorm in the projection MLP
    proj_act_fn: str = "gelu"  # Activation function for the projection MLP
    proj_dropout: float = 0  # Dropout rate for the projection MLP
    nth_layer: int = 13  # Number of layers to use from the WavLM model
    use_weighted_layer_sum: bool = True  # Whether to use weighted layer summation
    precision: str = "32"  # Precision for model computation (e.g., float32, float16)
    normalize_embed: bool = True  # Whether to normalize the embeddings
    output_dim: int = 1  # Output dimension for each axis
    target_transform: dict[str, dict[str, float]] | None = (
        None  # Target transformation configuration
    )
    freeze_encoder: bool = True  # trf encoder freeze true means no weight update

    def __post_init__(self):
        super().__init__()
        # Initialize the WavLM model with the default configuration
        amodel_cfg = DEFAULT_AUDIO_CFG
        self.wavlm_model = WavLM(amodel_cfg)
        wavlm_out_dim = (
            self.wavlm_model.cfg.encoder_embed_dim
        )  # Output dimension of WavLM encoder

        # Define the axes names for multi-output predictions
        self.axes_name = AXES_NAME

        # Create a projection layer (MLP) for each axis
        self.proj_layer = nn.ModuleDict(
            {
                x: nn.Sequential(
                    *create_mlp_block(
                        wavlm_out_dim,  # Input dimension from WavLM
                        self.output_dim,  # Output dimension for the axis
                        self.proj_num_layer,  # Number of layers in the MLP
                        self.proj_act_fn,  # Activation function
                        self.proj_ln,  # Whether to use LayerNorm
                        dropout=self.proj_dropout,  # Dropout rate
                    )
                )
                for x in self.axes_name  # Create one MLP per axis
            }
        )

        # Initialize layer weights for weighted layer summation if enabled
        if self.use_weighted_layer_sum:
            self.layer_weights = nn.ParameterDict(
                {
                    x: torch.nn.Parameter(torch.ones(self.nth_layer) / (self.nth_layer))
                    for x in self.axes_name  # One set of weights per axis
                }
            )

        # Map precision strings to PyTorch data types ()
        precision_map = {
            "64": torch.float64,  # Double precision
            "torch.float64": torch.float64,  # Double precision
            "32": torch.float32,  # Single precision
            "torch.float32": torch.float32,  # Single precision
            "16": torch.half,  # Half precision
            "torch.half": torch.half,  # Half precision
            "bf16": torch.bfloat16,  # Brain floating-point 16
            "torch.bfloat16": torch.bfloat16,  # Brain floating-point 16
        }
        # Change the precision to the Torch.dtype
        if type(self.precision) is str:
            self.precision = precision_map[self.precision]  # Set the precision

        # Enable AMP if using half precision
        self.enable_autocast = self.precision in {torch.half, torch.bfloat16}

        # Log the precision and autocast status
        logger.info(
            f"model precision: {self.precision} (type: {type(self.precision)}), enable autocast: {self.enable_autocast}",
        )

    def forward(self, batch):
        # Ensure the input batch contains 3-dimensional waveform data
        assert batch["wav"].ndim == 3

        # Extract waveform data from the batch and remove the channel dimension
        # Input shape: [B, C, T] -> Output shape: [B, T]
        wav = batch["wav"].squeeze(1)

        # Create a padding mask if "mask" exists in the batch, otherwise initialize a zero mask
        if "mask" in batch:
            padding_mask = ~batch["mask"].squeeze(1)
            padding_mask = padding_mask.to(torch.bool)
        else:
            padding_mask = torch.zeros_like(wav, dtype=torch.bool)

        # Use automatic mixed precision (AMP) for efficient computation
        with torch.amp.autocast(
            device_type=wav.device.type,
            dtype=self.precision,
            enabled=self.enable_autocast,
        ):
            # Normalize the waveform if the WavLM model configuration specifies normalization
            if self.wavlm_model.cfg.normalize:
                wav = torch.nn.functional.layer_norm(wav, wav.shape)

            # Extract features from the WavLM model
            # Returns all layer outputs and an embedding padding mask
            (_, all_outputs), embed_padding_mask = self.wavlm_model.extract_features(
                source=wav,
                padding_mask=padding_mask,
                output_layer=self.nth_layer,
                ret_layer_results=True,
            )

            # Stack all layer outputs along the last dimension
            # Shape: [T, B, C, L] where L is the number of layers
            all_outputs = torch.stack([gg[0] for gg in all_outputs], dim=-1)

            # Initialize a dictionary to store predictions for each axis
            preds = {}
            for name in self.axes_name:
                if self.use_weighted_layer_sum:
                    # Compute normalized weights for each layer using softmax
                    norm_weights = torch.nn.functional.softmax(
                        self.layer_weights[name], dim=-1
                    )  # Shape: [L]

                    # Compute a weighted sum of layer outputs
                    # Einsum notation: "tbcl,l->btc" combines layer outputs with weights
                    audio_embed = torch.einsum("tbcl,l->btc", all_outputs, norm_weights)
                else:
                    # Use the last layer's output if weighted layer sum is disabled
                    audio_embed = all_outputs[-1][0].transpose(1, 0)

                # Apply the embedding mask to ignore padding regions
                embed_mask = (
                    (~embed_padding_mask).unsqueeze(dim=-1).type_as(audio_embed)
                )
                # Compute the masked sum and normalize by the valid mask count
                audio_embed = (audio_embed * embed_mask).sum(dim=1) / embed_mask.sum(
                    dim=1
                ).clamp(min=1)

                # Normalize the embedding if specified in the configuration
                if self.normalize_embed:
                    audio_embed = torch.nn.functional.normalize(audio_embed, dim=-1)

                # Pass the embedding through the projection layer for the current axis
                # and remove the last dimension
                preds[name] = self.proj_layer[name](audio_embed).squeeze(-1)

        # Return the predictions for all axes
        return preds
