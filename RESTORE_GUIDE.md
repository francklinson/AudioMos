# voice_mos 代码包还原指南

> 导出日期：2026-12-26　分支：feat/music-quality-evaluation　基于提交：f0779b5（含其后工作区未提交的 start.sh 修改）
> 精简版：不含截图/文档附件/权重，仅代码与文档源文件（872 文件，17M）

## 包内容

| 目录/文件 | 说明 |
|---|---|
| `app/` | 主应用：FastAPI 服务 + 全部评分算法（UTMOS/NISQA/DNSMOS/PESQ/SI-SDR/ScoreQ/SAM-Judge/PEAQ/SNR 等） |
| `backend/` | Label Studio ML backend 对接层 |
| `frontend/` | 前端页面与静态资源 |
| `scripts/` | 实验编排、冒烟测试、模型评测、重跑历史任务等运维脚本 |
| `config/` | 配置文件 |
| `docs/` | 设计文档、实验报告、更新日志（CHANGELOG.md）；`docs/images/guide/` 截图与 ITU 标准 PDF 未含 |
| `third_party/singing_eval_labs/` | 唱歌/音乐质量评估第三方代码（GAME/SongEval/UltraSinger/aesca/swift-f0 等，**仅代码**） |
| `start.sh` | 服务启动脚本（含 GPU 自适应选卡、MALLOC_ARENA_MAX 内存修复） |
| `requirements.txt` | Python 依赖 |
| `需求.txt` | 原始需求文档 |
| `README.md` | 项目说明 |

## 不在包内、重建时需单独准备的资产

1. **模型权重 `models/`**（原目录约 9.2G）：UTMOSv2、DNSMOS/DNSMOS-C、ScoreQ(ONNX)、firered_vad、htdemucs、ced、wenet、GGUF 探针模型等。
   - UTMOSv2 为上游 v1.3.1.dev0 + 6 文件离线化定制，**不可直接覆盖升级**。
   - ScoreQ 权重须放 `models/scoreq/onnx`（含残片检查，勿依赖 `~/.cache`）。
   - NISQA 权重在 `app/algorithms/nisqa/weights/`（已在包内，nisqa.tar/nisqa_3000.tar）。
2. **前端引导截图**：原 `frontend/static/images/guide/` 27 张 PNG（约 25M），`docs/images/guide/` 为其副本，仅文档用，不影响功能。
3. **参考音频库 `data/ref/`**（约 13G）：须通过服务注册接口注册并带 `audio_type`(speech/music) 字段，手动放入未注册的音频**不参与匹配**。
4. **虚拟环境 `.venv/`**：用 `requirements.txt` 重建；裸 python 可能缺 `dtw`/`langid` 等依赖，一律用 `.venv/bin/python` 运行脚本。
5. **密钥 `.env.secret`**：含 JWT 签名密钥与 CAS 地址，严禁入库，需手动创建。
6. **第三方大权重**：`singing_eval_labs/models/`（GAME small/medium、audiobox-aesthetics）、`SongEval/ckpt/`、`aesca/pretrained/`。
7. **未入库文档附件**：`patent/`（专利交底 docx/md，67M）、`docs/*.docx`/`*.pptx`、`docs/transfer_quality/` ITU 标准 PDF、UTMOS 论文 poster——均为可另行拷贝的静态材料。
8. **运行时数据 `data/`**：任务结果 JSON、主观实验、留言板等。

## 重建步骤（概要）

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# 放置模型权重到 models/，注册参考音频，创建 .env.secret
# 检查 start.sh 中的路径与端口（服务默认 8390/8391）
./start.sh
python scripts/smoke_test.py   # 冒烟测试验证部署
```

## 注意事项

- `start.sh` 启动前会用 `nvidia-smi` 选最闲 GPU 渲染 runtime 配置，静态 `server_audiocity.json` 只是模板。
- 生产重启需 GPU 空闲窗口；改代码后必须真正重启服务才生效。
- 前端有强缓存，改前端后需强制刷新验证。
