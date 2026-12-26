# SALMONN-SQA 基线对照调研全过程实录

> 时间：2026-12-14 13:55 – 18:30（约 4.5 小时，含等待下载）
> 结论报告：`report.md`（同目录）。本文记录全过程——踩坑、决策链、命令与验证方法，供后续同类调研（下载现成权重做横评）直接复用。
> 背景：设计文档 `docs/salmonn_sqa_baseline_design.md`（2026-12-14 上午编写），本日执行。

---

## 0. 调研目标（从设计文档继承）

回答一个问题：**"从头微调通用音频 LLM"（主线，Qwen+QualiSpeech）是否优于"现成的质量评估专用微调权重"（SALMONN-SQA）**。若后者在英文素材上显著更好且中文降级可用，主线微调优先级可下调。全部为推理验证，无训练。

## 1. 环境勘察（起点）

| 检查项 | 结果 | 影响 |
|---|---|---|
| GPU | 8×4090，最闲卡仅 479MB 占用 | fp16 约 15GB 单卡可行，选卡 7 跑全程 |
| 磁盘 | 146GB 可用 | 全套权重 ~20GB 无压力 |
| P4 探针素材 | `data/probe/p4/` 34 条，**16kHz 单声道 12s** | 与 SALMONN 输入要求（16kHz）完全一致，零预处理 |
| 素材语言 | 源为 `data/ref/ref_001/ref_002.wav`——**中文语音** | E5（中文短板）被 E1/E2 隐式覆盖，不需要另备英文子集 |
| 主 venv | transformers 5.9 / torch 2.13 | 与 SALMONN 锁定版本（4.28/2.0.1）严重不兼容，必须独立环境 |
| M0 报告资产 | 探针注入器/分析器、Ming3-Tiny 44 条听审输出 | 对照基线现成，横评只差 SALMONN 侧数据 |

## 2. 源码与权重获取（踩坑最密集的阶段）

### 2.1 找仓库

设计文档只写了"speech_quality_assessment 分支"，没写仓库归属。GitHub `git ls-remote` 在本网络不可用（无法交互输凭据），改用 `codeload.github.com` 的 HTTP 状态码探测：

```
bytemd/SALMONN → 404（猜错）
OpenMOSS/SALMONN → 404（猜错）
bytedance/SALMONN → speech_quality_assessment 分支 200 ✓
```

**发现**：bytedance/SALMONN 没有 main/master 分支——代码在 `salmonn` 分支，数据构造脚本在 `speech_quality_assessment` 分支，两个分支各拉 tarball 合并使用（代码 + SQA prompts/data_scripts）。

### 2.2 权重清单与获取方式

| 权重 | 大小 | 来源 | 踩坑 |
|---|---|---|---|
| `finetuned_SALMONN_7B.pth` / `_2.pth` | 各 0.36GB | hf-mirror `tsinghua-ee/Speech_Quality_Assessment` | 无，aria2 直拉 |
| data_json 标注 | ~30MB | 同上 | git sparse-clone 报 `expected 'packfile'` → 改逐文件 curl |
| Vicuna-7B-v1.5 | 13.5GB（2 分片） | hf-mirror `lmsys/vicuna-7b-v1.5` | **下载中途无流量卡死**（见 2.3） |
| Whisper-large-v2 | 6.2GB | hf-mirror（safetensors 版） | 无 |
| BEATs_iter3.pt | 361MB | —— | **官方 Azure blob SAS 签名过期失效** → HF 搜镜像，`lpepino/beats_ckpts` 可用 |

### 2.3 hf-mirror 大文件卡死问题（重要坑，第二次遇到）

Vicuna 分片 1 下到 76.3% 后完全停滞：TCP 连接 ESTABLISHED、aria2 进程活着，但 **10 分钟 0 个 piece 完成**（解析 .aria2 控制文件 bitfield 确认）。这是 M0 报告"hf-mirror CDN 签名 URL 过期"坑的变体。

**处置**：杀掉 aria2 → 带 `-c` 重启续传 → 立即恢复满速完成。**结论：hf-mirror 大文件长时间无进度时，直接杀进程重启续传，不要干等。**

辅助诊断手段（本次新写，可复用）：解析 `.aria2` 控制文件 bitfield 算完成百分比：

```python
idx = data.find(struct.pack('>Q', total_size))   # 定位 totalLength 字段
off = idx + 16
bflen = struct.unpack('>I', data[off:off+4])[0]  # bitfield 位数
bf = data[off+4:off+4+(bflen+7)//8]
done = sum(bin(x).count('1') for x in bf)
```

### 2.4 下载完整性验证

不用 md5（大文件太慢），用两条轻量校验：
- HTTP `x-linked-size` 头与本地文件字节数严格相等（分片 1: 9976634558 ✓，分片 2: 3500315539 ✓）
- whisper 用 `model.safetensors`（6.17GB）而非 pytorch_model.bin，加载时结构级验证

## 3. 独立环境搭建

### 3.1 版本策略

SALMONN requirements 锁 transformers==4.28 / peft==0.3 / torch==2.0.1，其 vendor 的 `modeling_llama.py`/`modeling_whisper.py` 深度依赖 4.28 内部 API（`_expand_mask`、`_make_causal_mask` 等），在主 venv（5.9）下必炸。用 pyenv 的 3.11.11 建独立 `.venv_salmonn/`，不动主环境。

### 3.2 依赖安装的三个坑

1. **pytorch.org 官方源极慢**（~50KB/s，24 分钟 68MB/2.3GB）→ 从 tuna pypi index 解析出 `torch-2.0.1-cp311-manylinux1` wheel 的直链，aria2 满速拉本地安装。torchaudio 2.0.2 同法。
2. **numpy 2.x 与 torch 2.0.1 二进制不兼容**（`_ARRAY_API not found`）→ 钉死 `numpy<2`（1.26.4）。
3. **transformers 4.28 加载 safetensors 格式 whisper 需要 safetensors 包**，但它不在 SALMONN 的 requirements 里——报错信息具有误导性（说找不到 pytorch_model.bin），实际装上 safetensors 就好。

最终依赖清单：torch 2.0.1+cu117 / torchaudio 2.0.2 / transformers 4.28.0 / peft 0.3.0 / omegaconf / safetensors / numpy<2 / soundfile / librosa / sentencepiece / accelerate。

## 4. 模型加载与增量权重验证（本次调研的方法学核心）

### 4.1 加载调试链

按报错依次修：`omegaconf` 缺失 → `torchaudio` 缺失 → 自建 `sqa_eval_config.yaml`（设计文档要求"底座→增量"拼装顺序）→ prompt_path 相对路径找不到（工作目录原因，改 `salmonn_sqa_eval.py` 内统一绝对路径）→ safetensors 缺失。加载耗时 191s（大头是 13.5GB Vicuna CPU 读入）。

### 4.2 增量权重真载入验证（关键步骤，勿省）

`load_state_dict(strict=False)` 的最大风险是**静默不匹配**——键名对不上时零报错、模型仍是随机初始化，后面的实验全是废数据。本次用逐位对比确认：

```python
ckpt = torch.load('finetuned_SQA_LMONN_7B.pth')['model']
torch.allclose(model.ln_speech.weight.data, ckpt['ln_speech.weight'])       # True
torch.allclose(model.speech_llama_proj.weight.data, ckpt['speech_llama_proj.weight'])  # True
torch.allclose(model.speech_query_tokens.data, ckpt['speech_query_tokens']) # True
```

另外两个结构性验证（回答"拼装是否正确"）：
- crossattention `key.weight` 形状 (768, 2048)：2048 = Whisper d_model 1280 + BEATs embed_dim 768 → **双编码器通路确认生效**
- LoRA 仅 q_proj/v_proj、r=8、全部 32 层 → 与论文描述一致

**结论：凡用 strict=False 加载增量权重的实验，必须做这一步，否则结论不可信。**

## 5. 实验执行

评测脚本 `scripts/salmonn_sqa_eval.py`（infer/analyze 两模式，断点续跑，prompt 逐字抄 SQA 分支 test_prompts.json——**严禁改写措辞**，这是 Jev-Tiny 四轮教训的既定纪律）。

| 步骤 | 内容 | 耗时 |
|---|---|---|
| 冒烟 | 4 条 onlyscore + 4 条 description 单点验证 | ~10 min |
| E1 | onlyscore 全量 34 条（~0.9s/条） | ~5 min |
| E1b | onlyscore_nisqa 全量 34 条（NISQA 口径与 P4 劣化分布最接近，主动加测） | ~5 min |
| E2 | description 全量 34 条（~1.5s/条） | ~6 min |
| E3 | ABtest 6 组对子，`_2` 二阶段权重，按 SOMOS 训练形态拼接（1s 静音间隔） | ~10 min |
| E4 | 静音/纯白噪声探针（onlyscore + description 双模式） | ~3 min |
| E5 | 中文开放问答 ×2 条 + ASR 模板验证音频编码通路 | ~5 min |

冒烟阶段即发现两个信号：clipping_L4 给 2 分（方向正确，模型在听）、lowpass_L4 给 6 分（轴失效前兆）——后续全量数据证实了这两个信号的普遍性。

原始输出落盘 `data/probe/results/salmonn-sqa/`（103 个文件），分析汇总 `analysis.json` + `probes.json`。

## 6. 结果与结论（详见 report.md，此处只列决策链）

1. E1：steady_noise ρ=-0.855 / clipping -0.684 / dropout -0.481 / **lowpass 0.0 全档失效**；L1/L2 全漏 → 不优于现有数值栈 → 命中设计文档 §3.3 判据第二行
2. E2：34 条仅 13 个唯一文本，clean 与轻度劣化一字不差 → 描述维度覆盖合格但灵敏度不合格
3. E3：不输出 former/latter，相同对子与优劣对子输出无差别 → AB 头分布外失效，出局
4. E4：静音 2.5 分未坍缩（✓）但描述瞎编；纯白噪声空输出（须防御）
5. E5：中文降级可用；**SQA 微调覆写通用能力**（转写模板返回质量描述、内容问答返回 "It"）
6. **终裁：维持 SALMONN 仅作对照的原决策，不接入平台，主线微调优先级不变**

对主线的三条增量认知（写进报告第八节）：
- 模板回译数据教不会轻度劣化感知 → 佐证 QualiSpeech 真实推理描述的价值
- 质量微调会覆写底座能力 → 主线须考虑数据配比/LoRA 隔离
- 探针须同时防"瞎编"与"崩溃"两种失败 → 写入主线验收协议

## 7. 资产清单与处置

| 资产 | 位置 | 处置 |
|---|---|---|
| 权重 ~20GB | `models/salmonn_sqa/{sqa,base}/` | 保留（复验用；BEATs 取自 hf-mirror `lpepino/beats_ckpts`） |
| 代码 | `salmonn_code/`（salmonn 分支 + SQA prompts 合入） | 保留 |
| 评测脚本 | `scripts/salmonn_sqa_eval.py` | 保留，可复用做其他权重横评 |
| 原始结果 | `data/probe/results/salmonn-sqa/` | 保留 |
| 独立环境 | `.venv_salmonn/` | 保留（勿与主 venv 混用） |
| 结论报告 | `docs/experiments/salmonn_sqa_baseline/report.md` | 已存档 |
| 记忆 | `salmonn-sqa-baseline-rejected` | 已写入 MEMORY.md |

## 8. 工时复盘

设计文档估计 2 天，实际 4.5 小时（含约 2 小时下载等待）。快的原因：P4 素材复用零成本、Ming3 基线输出现成、横评判据在设计文档阶段已冻结（E1-E5 + §3.3 决策规则，执行时无需现场发明标准）。

## 9. 可复用的方法论清单

1. GitHub 不可达时用 `codeload.github.com/{repo}/tar.gz/refs/heads/{branch}` 探测分支存在性
2. hf-mirror 大文件：aria2 `-c -x16` + 卡死即杀即续；`x-linked-size` 头校验完整性
3. 官方直链失效（Azure SAS 过期）→ HF 全站搜文件名找社区镜像
4. pytorch.org 慢 → tuna pypi 解析 wheel 直链 aria2 拉
5. 老 torch 栈：numpy 必须 <2；transformers 4.28 + safetensors 格式模型需手动装 safetensors
6. **strict=False 加载后必须 torch.allclose 验证增量权重真载入**——本次调研最值得沉淀的一条
7. prompt 逐字抄官方 catalog/test_prompts，问法改一个词都可能改变输出分布
8. 冒烟先行：4 条样本 10 分钟就能提前看到"在听"与"轴失效"两个关键信号
