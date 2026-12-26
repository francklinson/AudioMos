# Speech quality with respect to discontinuities

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Use the human discontinuity quality dimension; higher means fewer problems.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/2e24e465731963e98d81f4b2.wav) | `3.6366748166666696` |
| 2 | [audio_0](../../audios/tasks/0240c880c819b3fa01e78e39.wav) | `3.6052811499999997` |
| 3 | [audio_0](../../audios/tasks/c540e15a2a5af9a0f4255809.wav) | `3.5963498416666697` |
| 4 | [audio_0](../../audios/tasks/cba9e58802dc16001a198036.wav) | `3.54953275` |
| 5 | [audio_0](../../audios/tasks/989c7a99436de30a8236dc8c.wav) | `2.4757039416666697` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task discontinuity --sample 1 --print-request
python examples/task_demo.py --task discontinuity --sample 1 --validate-only
python examples/task_demo.py --task discontinuity --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [NISQA recipe](../../../benchmark/discontinuity/NISQA/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

```bash
python finetune/train.py --data examples/tasks/discontinuity/samples.jsonl --allow-eval-examples --validate-only
CUDA_VISIBLE_DEVICES=0 python finetune/train.py \
  --data examples/tasks/discontinuity/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/discontinuity-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
