"""
SAM-Audio Judge 无参考评分（恒等口径）

Meta SAM-Audio 论文配套的"裁判"评分模型（facebook/sam-audio-judge 的开源镜像
ml-resources/sam-audio-judge），4 维输出 1~5 分，无需干净参考：
- judge_overall:      总体分离/增强质量
- judge_recall:       目标内容保留度（该保的有没有保住）
- judge_precision:    干净度（该去的有没有去干净）
- judge_faithfulness: 忠实度（提取结果与文本描述的语义一致性）

恒等口径：input_audio == separated_audio == 待测音频，描述词 "clean speech"。
衡量待测音频自身作为"干净语音提取结果"的达标程度，与 DNSMOS/NISQA 同组使用。

模型加载三处依赖（离线部署，路径默认写死、环境变量可覆盖）：
- sam-audio-repo           （sam_audio 官方包）
- vendor/perception_models （PEAV Transformer 底座）
- vendor/dacvae            （codec）

权重为官方 model.safetensors（新版代码命名，直接对齐）+ codec 段键名映射
（dac_vae_encoder.* 旧 descript 命名 → audio_codec.* dacvae 命名）。
fp16 在部分输入上注意力溢出出 NaN，必须 bf16（与 fp32 分数一致）。
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# 依赖路径（环境变量可覆盖；三处均为本机部署的实际位置）
_AUDIO_CITY = "/mnt/test/scripts/audio_city"
_SAM_AUDIO_REPO = os.environ.get("SAM_AUDIO_REPO", "/mnt/test/scripts/sam-audio-repo")
_PERCEPTION_MODELS = os.environ.get("SAM_JUDGE_PERCEPTION_MODELS", _AUDIO_CITY + "/vendor/perception_models")
_DACVAE = os.environ.get("SAM_JUDGE_DACVAE", _AUDIO_CITY + "/vendor/dacvae")


def _ensure_dep_paths():
    """注入依赖包路径（幂等、冲突感知）。

    sam_audio 以裸名引用 vendor 顶层包（from core... / import dacvae），
    append 会被 site-packages 同名包抢先，故只能 insert(0)。但为避免
    无遮蔽需求时污染 sys.path / 遮蔽其他模块，仅当裸名尚不可解析时注入；
    若裸名已被别的包占用，打 warning 暴露环境冲突而不是静默遮蔽。
    """
    import importlib.util
    for top_level, p in (("sam_audio", _SAM_AUDIO_REPO),
                         ("core", _PERCEPTION_MODELS),
                         ("dacvae", _DACVAE)):
        if not p:
            continue
        if importlib.util.find_spec(top_level) is not None:
            if p not in sys.path:
                print(f"警告: 顶层包名 {top_level!r} 已可解析，未注入 {p}"
                      f"（若非本模块所需来源，请检查环境冲突）")
            continue
        if p not in sys.path:
            sys.path.insert(0, p)
    # triton cache 属主坑（root 属主的 ~/.triton/cache 会 PermissionError）
    os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton-cache")


# 可用性探测：先注入依赖路径再 import（模块级 try/except 供外部快速判断）
_ensure_dep_paths()
try:
    import sam_audio
    SAM_JUDGE_AVAILABLE = True
except ImportError as e:
    sam_audio = None
    SAM_JUDGE_AVAILABLE = False
    print(f"警告: sam_audio 未导入，SAM-Audio Judge 评分将不可用 - {e}")


# ── codec 键名映射（descript 旧命名 → dacvae 新命名）──────────────────
# 官方 model.safetensors 的 transformer/text/head 段已是新版代码命名，
# 但 codec 段（dac_vae_encoder.*）仍是旧 descript 命名，需转换：
# - weight_norm conv: 普通 weight 拆 (weight_v, weight_g)，g=||v|| 时合成 weight=v 原值
# - res_unit/snake/conv 结构层级偏移
def _wnorm(v: torch.Tensor):
    """普通 conv/linear weight -> weight_g（g=||v|| 时合成 weight=v 原值）。"""
    v = v.clone().float()
    return v.norm(dim=tuple(range(1, v.dim())), keepdim=True)


def _build_codec_mapping(old_keys):
    """旧 descript codec 键 → (新 dacvae 键, 变换)。返回 {new_key: (old_key, transform)}。"""
    mapping = {}
    for ok in old_keys:
        parts = ok.split(".")
        if ok.startswith("audio_codec.encoder.conv1."):
            if ok.endswith(".weight"):
                mapping["audio_codec.encoder.block.0.weight_v"] = (ok, "v")
                mapping["audio_codec.encoder.block.0.weight_g"] = (ok, "g")
            else:
                mapping["audio_codec.encoder.block.0.bias"] = (ok, "id")
        elif ok.startswith("audio_codec.encoder.block."):
            N = int(parts[3])
            rest = parts[4:]
            newN = N + 1
            head = rest[0]
            if head.startswith("res_unit"):
                ru_idx = int(head.replace("res_unit", "")) - 1
                sub = rest[1]  # snake1 / conv1 / snake2 / conv2
                if sub.startswith("snake"):
                    inner = 0 if sub == "snake1" else 2
                    mapping[f"audio_codec.encoder.block.{newN}.block.{ru_idx}.block.{inner}.alpha"] = (ok, "id")
                elif sub == "conv1":
                    if ok.endswith(".weight"):
                        mapping[f"audio_codec.encoder.block.{newN}.block.{ru_idx}.block.1.weight_v"] = (ok, "v")
                        mapping[f"audio_codec.encoder.block.{newN}.block.{ru_idx}.block.1.weight_g"] = (ok, "g")
                    else:
                        mapping[f"audio_codec.encoder.block.{newN}.block.{ru_idx}.block.1.bias"] = (ok, "id")
                elif sub == "conv2":
                    if ok.endswith(".weight"):
                        mapping[f"audio_codec.encoder.block.{newN}.block.{ru_idx}.block.3.weight_v"] = (ok, "v")
                        mapping[f"audio_codec.encoder.block.{newN}.block.{ru_idx}.block.3.weight_g"] = (ok, "g")
                    else:
                        mapping[f"audio_codec.encoder.block.{newN}.block.{ru_idx}.block.3.bias"] = (ok, "id")
            elif head == "snake1":
                mapping[f"audio_codec.encoder.block.{newN}.block.3.alpha"] = (ok, "id")
            elif head == "conv1":
                if ok.endswith(".weight"):
                    mapping[f"audio_codec.encoder.block.{newN}.block.4.weight_v"] = (ok, "v")
                    mapping[f"audio_codec.encoder.block.{newN}.block.4.weight_g"] = (ok, "g")
                else:
                    mapping[f"audio_codec.encoder.block.{newN}.block.4.bias"] = (ok, "id")
        elif ok == "audio_codec.encoder.snake1.alpha":
            mapping["audio_codec.encoder.block.5.alpha"] = (ok, "id")
        elif ok.startswith("audio_codec.encoder.conv2."):
            if ok.endswith(".weight"):
                mapping["audio_codec.encoder.block.6.weight_v"] = (ok, "v")
                mapping["audio_codec.encoder.block.6.weight_g"] = (ok, "g")
            else:
                mapping["audio_codec.encoder.block.6.bias"] = (ok, "id")
        elif ok.startswith("audio_codec.bottleneck.in_proj."):
            if ok.endswith(".weight"):
                mapping["audio_codec.quantizer.in_proj.weight_v"] = (ok, "v")
                mapping["audio_codec.quantizer.in_proj.weight_g"] = (ok, "g")
            else:
                mapping["audio_codec.quantizer.in_proj.bias"] = (ok, "id")
        elif ok.startswith("audio_codec.bottleneck.out_proj."):
            if ok.endswith(".weight"):
                mapping["audio_codec.quantizer.out_proj.weight_v"] = (ok, "v")
                mapping["audio_codec.quantizer.out_proj.weight_g"] = (ok, "g")
            else:
                mapping["audio_codec.quantizer.out_proj.bias"] = (ok, "id")
    return mapping


class SamJudgeScore:
    """SAM-Audio Judge 恒等口径无参考评分"""

    PROMPT = "clean speech"   # 恒等口径下的固定描述词
    BATCH_SIZE = 4            # 两路音频都要过 codec，比天梯榜单路批 8 保守
    RESULT_KEYS = ("judge_overall", "judge_recall", "judge_precision", "judge_faithfulness")

    def __init__(self):
        print(f"\n[SAM-Judge] 初始化模型...")
        start_time = time.time()

        if not SAM_JUDGE_AVAILABLE:
            raise ImportError("sam_audio 未安装")

        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self.model_dir = os.path.join(project_root, 'models', 'sam_audio_judge')
        if not os.path.exists(os.path.join(self.model_dir, 'model.safetensors')):
            raise FileNotFoundError(
                f"SAM-Audio Judge 权重未找到: {self.model_dir}/model.safetensors "
                f"（约 6.1GB，来自 ml-resources/sam_audio-judge 镜像；含 config/tokenizer）")

        _ensure_dep_paths()
        # 依赖路径存在性检查（缺一处给出明确提示而不是晦涩的 import 错）
        for label, p in (("sam_audio", _SAM_AUDIO_REPO), ("perception_models", _PERCEPTION_MODELS), ("dacvae", _DACVAE)):
            if not os.path.isdir(p):
                raise FileNotFoundError(f"SAM-Judge 依赖目录不存在: {label} -> {p}（可用环境变量覆盖路径）")

        from sam_audio import SAMAudioJudgeModel, SAMAudioJudgeProcessor
        from sam_audio.model.config import SAMAudioJudgeConfig
        from safetensors.torch import load_file

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[SAM-Judge] 使用设备: {device}")
        self.device = device
        self.use_bf16 = device.type == 'cuda'   # cpu 上用 fp32

        with open(os.path.join(self.model_dir, 'config.json')) as f:
            config = SAMAudioJudgeConfig(**json.loads(f.read()))
        model = SAMAudioJudgeModel(config)

        raw = load_file(os.path.join(self.model_dir, 'model.safetensors'), device='cpu')
        # transformer/text/head 段直接对齐；codec 段需键名映射
        codec_old = {"audio_codec." + k[len("dac_vae_encoder."):]: v
                     for k, v in raw.items() if k.startswith("dac_vae_encoder.")}
        mapping = _build_codec_mapping(codec_old.keys())
        sd = {k: v for k, v in raw.items() if not k.startswith("dac_vae_encoder.")}
        for nk, (ok, tr) in mapping.items():
            v = codec_old[ok]
            sd[nk] = {"v": v, "g": _wnorm(v)}.get(tr, v)  # id 变换也走 v
        model.load_state_dict(sd, strict=True)
        del raw, sd

        # 先在 CPU 上转 bf16 再上卡：fp32 整模型上卡瞬时峰值 ~9GB+，
        # CPU 侧转换后上卡峰值减半
        if self.use_bf16:
            model = model.eval().to(torch.bfloat16).to(device)
        else:
            model = model.eval().to(device)
        self.model = model

        self.processor = SAMAudioJudgeProcessor.from_pretrained(self.model_dir)

        init_time = time.time() - start_time
        print(f"[SAM-Judge] 模型初始化完成 (耗时: {init_time:.2f}s)")

    def get_mos(self, file_list) -> dict:
        """恒等口径评分：input_audio = separated_audio = 待测文件。

        Returns:
            {judge_overall: [...], judge_recall: [...],
             judge_precision: [...], judge_faithfulness: [...]}
        """
        results = {k: [0.0] * len(file_list) for k in self.RESULT_KEYS}
        if not file_list:
            return results

        # 小批推理；批内长度差过大时 padding 浪费，批大小保持保守
        for i in range(0, len(file_list), self.BATCH_SIZE):
            chunk = [str(f) for f in file_list[i:i + self.BATCH_SIZE]]  # processor 需要 str 路径
            try:
                batch_scores = self._score_batch(chunk)
                for j, s in enumerate(batch_scores):
                    for k in self.RESULT_KEYS:
                        v = s.get(k, 0.0)
                        results[k][i + j] = float(v) if np.isfinite(v) else 0.0
            except Exception as e:
                # 整批失败时逐个降级重试，定位坏样本
                print(f"SAM-Judge 批量评分失败 ({e[:120] if isinstance(e, str) else str(e)[:120]})，逐个重试...")
                for j, f in enumerate(chunk):
                    try:
                        s = self._score_batch([f])[0]
                        for k in self.RESULT_KEYS:
                            v = s.get(k, 0.0)
                            results[k][i + j] = float(v) if np.isfinite(v) else 0.0
                    except Exception as e2:
                        print(f"SAM-Judge 评分失败 {f}: {str(e2)[:200]}")

        return results

    def _score_batch(self, files) -> list:
        torch_lib = torch
        with torch_lib.inference_mode():
            inputs = self.processor(
                text=[self.PROMPT] * len(files),
                input_audio=files,
                separated_audio=files,   # 恒等口径
            ).to(self.device)
            if self.use_bf16:
                inputs = {k: (v.to(torch_lib.bfloat16) if v.dtype == torch_lib.float32 else v)
                          for k, v in inputs.items()}
            res = self.model(**inputs)
        out = []
        for i in range(len(files)):
            out.append({
                "judge_overall": float(res.overall[i]),
                "judge_recall": float(res.recall[i]),
                "judge_precision": float(res.precision[i]),
                "judge_faithfulness": float(res.faithfulness[i]),
            })
        return out
