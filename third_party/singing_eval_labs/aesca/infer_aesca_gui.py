# Copyright (c) 2026 CyberAgent, Inc.
# This source code is licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import os
import warnings

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from infer_aesca import ExtendAesPredictor

warnings.filterwarnings("ignore", category=FutureWarning)

# --- Model list ---
InferenceResult = dict[str, str]

project_names = ["Ensemble", "1", "2", "3", "4"]
project_labels = [
    "KAN #1-#4 (Ensemble)",
    "KAN #1",
    "KAN #2",
    "KAN #3",
    "KAN #4",
]
label_to_project = dict(zip(project_labels, project_names, strict=True))
project_to_label = dict(zip(project_names, project_labels, strict=True))

# --- Model instance cache ---
_predictor_cache: dict[str, ExtendAesPredictor] = {}


def get_predictor(project_name: str) -> ExtendAesPredictor:
    """
    Get model instance from project name.
    """
    # use cache if available
    if project_name in _predictor_cache:
        return _predictor_cache[project_name]

    # load model
    ckpt_path = f"pretrained/kan/{project_name}/checkpoints/best_epoch.pth"
    predictor = ExtendAesPredictor(checkpoint_pth=ckpt_path, data_col="data_path")
    _predictor_cache[project_name] = predictor
    return predictor


def run_infer_direct(
    audio_path: str,
    project_name: str,
) -> tuple[InferenceResult | None, str]:
    """
    Directly call the model for inference and return the result.
    """
    sample_id = os.path.basename(audio_path)
    batch = [{"data_path": audio_path, "sample_id": sample_id}]

    print(f"Running inference for model #{project_name}...")
    predictor = get_predictor(project_name)
    output = predictor.forward(batch)
    if output and isinstance(output, list):
        result = output[0]
        # Return only PQ, PC, CE, CU
        return {
            "Sample": str(sample_id),
            "Model": str(project_to_label.get(project_name, project_name)),
            "Production Quality (PQ)": f"{float(result.get('PQ', 0)):.3f}",
            "Production Complexity (PC)": f"{float(result.get('PC', 0)):.3f}",
            "Content Enjoyment (CE)": f"{float(result.get('CE', 0)):.3f}",
            "Content Usefulness (CU)": f"{float(result.get('CU', 0)):.3f}",
        }, f"Success: proposed-kan #{project_name}."
    else:
        return None, "Could not get inference result."


def run_infer_direct_ensemble(
    audio_path: str,
    project_name: str,
) -> tuple[InferenceResult | None, str]:
    """
    For KAN #1-4 ensemble: Returns weighted average for PQ, PC, CE, CU.
    """
    sample_id = os.path.basename(audio_path)
    batch = [{"data_path": audio_path, "sample_id": sample_id}]
    # 16 weights: 4 metrics × 4 models
    weights = {
        "CE": [0.65, 0.00, 0.25, 0.10],
        "CU": [0.00, 0.35, 0.35, 0.30],
        "PC": [0.55, 0.00, 0.30, 0.15],
        "PQ": [0.15, 0.55, 0.15, 0.15],
    }
    results = []
    for _idx, pn in enumerate(["1", "2", "3", "4"]):
        print(f"Ensemble: Running inference for model #{pn}...")
        predictor = get_predictor(pn)
        output = predictor.forward(batch)
        if output and isinstance(output, list):
            results.append(output[0])
        else:
            return None, f"Could not get inference result for model {pn}."

    def weighted_avg(key: str) -> str:
        ws = weights[key]
        return f"{sum(ws[j] * float(results[j].get(key, 0)) for j in range(4)):.3f}"

    return {
        "Sample": str(sample_id),
        "Model": "KAN #1-#4 (Ensemble)",
        "Production Quality (PQ)": weighted_avg("PQ"),
        "Production Complexity (PC)": weighted_avg("PC"),
        "Content Enjoyment (CE)": weighted_avg("CE"),
        "Content Usefulness (CU)": weighted_avg("CU"),
    }, "Success: KAN #1-#4 (Ensemble)."


def create_infer_interface() -> gr.Blocks:
    custom_css = """
    body, .gradio-container {
        font-family: Arial, Helvetica, "sans-serif" !important;
    }
    """
    with gr.Blocks(
        title="AESCA Inference Demo", theme=gr.themes.Soft(), css=custom_css
    ) as iface:
        gr.Markdown("# AESCA: Inference Demo")
        gr.Markdown(
            "Paper: K. Yamamoto, K. Miyazaki, and S. Seki, ``The T12 System for AudioMOS Challenge 2025: Audio Aesthetics Score Prediction System Using KAN- and VERSA-based Models,'' accepted to ASRU 2025."
        )
        gr.Markdown(
            "In this demo, you can use the ensemble of proposed-kan #1-#4 models or each model to evaluate an audio file (WAV/MP3)."
        )
        gr.Markdown(
            "Upload an audio file (WAV/MP3) to evaluate it using the model. The results will be displayed in JSON format and radar chart."
        )
        with gr.Row():
            with gr.Column():
                audio_input = gr.Audio(
                    label="Upload Audio File (WAV/MP3)",
                    type="filepath",
                    format=None,
                    editable=False,
                    value="./samples/shibuya-scramble-crossing.mp3",
                )
                project_dropdown = gr.Dropdown(
                    choices=project_labels,
                    value=project_labels[0],
                    label="Select Model Name",
                )
            with gr.Column():
                result_box = gr.JSON(label="Evaluation Results")
                radar_plot = gr.Plot(label="Radar Chart")
        infer_btn = gr.Button("Start Inference", variant="primary")

        def infer_fn(
            audio_path: str | None,
            project_label: str,
        ) -> tuple[InferenceResult | None, Figure | None]:
            if not audio_path:
                return None, None
            ext = os.path.splitext(audio_path)[1].lower()
            if ext not in [".wav", ".mp3"]:
                return None, None
            project_name = label_to_project.get(project_label, project_names[0])

            if project_name == "Ensemble":
                print("Running ensemble inference...")
                result, status = run_infer_direct_ensemble(audio_path, project_name)
            else:
                print("Running inference...")
                result, status = run_infer_direct(audio_path, project_name)

            # Prepare data for radar chart
            radar_fig = None
            if result:
                pq = float(result.get("Production Quality (PQ)", 0))
                pc = float(result.get("Production Complexity (PC)", 0))
                ce = float(result.get("Content Enjoyment (CE)", 0))
                cu = float(result.get("Content Usefulness (CU)", 0))
                labels = ["PC", "PQ", "CU", "CE"]
                values = [pc, pq, cu, ce]
                values += [values[0]]
                labels += [labels[0]]
                angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=True)
                fig, ax = plt.subplots(subplot_kw={"polar": True}, figsize=(2.5, 2.5))
                ax.plot(angles, values, "o-", linewidth=2)
                ax.fill(angles, values, alpha=0.25)
                ax.set_thetagrids(angles[:-1] * 180 / np.pi, labels[:-1])
                ax.set_ylim(0, 10)
                radar_fig = fig
            return result, radar_fig

        infer_btn.click(
            fn=infer_fn,
            inputs=[audio_input, project_dropdown],
            outputs=[result_box, radar_plot],
        )
    return iface


if __name__ == "__main__":
    print("Starting AESCA Inference Web App...")
    print("Creating interface...")
    app = create_infer_interface()
    print("Launching app...")
    port = int(os.environ.get("PORT", 8080))
    app.launch(server_name="0.0.0.0", server_port=port, share=False, debug=False)
