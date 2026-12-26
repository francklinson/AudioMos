# Copyright (c) 2026 CyberAgent, Inc.
# This source code is licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import warnings

import torch
from kat_rational import KAT_Group
from torch import nn

from .aes import AesMultiOutput

warnings.filterwarnings("ignore", category=FutureWarning)


class ExtendedAesModel(nn.Module):
    def __init__(self, base_model_name: str, project_name: str):
        """
        Initialize the extended model.

        Args:
            base_model_name (str): Name of the base model
            project_name (str): Name of the project to customize the model behavior.
        """
        super().__init__()
        self.project_name = project_name  # Store the project name

        # Load the base model
        if base_model_name == "pretrained/base":
            base_dir = "pretrained/base/audiobox-aesthetics"
            import json, os
            cfg_path = os.path.join(base_dir, "config.json")
            if not os.path.exists(cfg_path):
                raise FileNotFoundError(cfg_path)
            import torch as _torch
            from .aes import AesMultiOutput
            cfg = json.load(open(cfg_path))
            self.base_model = AesMultiOutput(**{
                "proj_num_layer": cfg["proj_num_layer"], "proj_ln": cfg["proj_ln"],
                "proj_act_fn": cfg["proj_act_fn"], "proj_dropout": cfg["proj_dropout"],
                "nth_layer": cfg["nth_layer"], "use_weighted_layer_sum": cfg["use_weighted_layer_sum"],
                "precision": cfg["precision"], "normalize_embed": cfg["normalize_embed"],
                "output_dim": cfg["output_dim"],
                "target_transform": cfg["target_transform"],
            })
            self.base_model.axes_name = ["CE", "CU", "PC", "PQ"]
        elif base_model_name == "facebook/audiobox-aesthetics":
            # Load from Hugging Face
            self.base_model = AesMultiOutput.from_pretrained(base_model_name)
        else:
            # Error
            raise ValueError(f"Unsupported base_model_name: {base_model_name}")

        # Proposed-KAN: Modify the MLP layers with KAT_Group layers
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device_str = str(self.device)
        for axis in self.base_model.axes_name:
            proj_layer = [KAT_Group(mode="identity", device=device_str)]
            for layer in self.base_model.proj_layer[axis]:
                if isinstance(layer, nn.GELU):
                    proj_layer.append(KAT_Group(mode="gelu", device=device_str))
                else:
                    proj_layer.append(layer)
            self.base_model.proj_layer[axis] = nn.Sequential(*proj_layer)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Forward pass of the extended model.

        Args:
            batch (dict): Input data (e.g., waveforms).

        Returns:
            dict: A dictionary containing the proposed-kan model outputs.
        """
        # Get the outputs from the proposed-kan model
        base_preds = self.base_model(batch)

        # Prepare the final predictions dictionary
        preds = {axis: base_preds[axis] for axis in self.base_model.axes_name}

        return preds  # Outputs from the proposed-kan model
