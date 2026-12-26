# 主观打分功能设计方案

## 一、功能定位

在 AudioMOS 系统中新增**主观评测**模块，与现有客观 MOS 评分并列，支持多种标准主观打分范式，结果可分析、可视化。

## 二、支持的打分类型

参考 webMUSHRA 的试验类型体系，结合实际需求，首期支持 4 种：

| 类型 | 标准依据 | 交互方式 | 适用场景 |
|------|----------|----------|----------|
| **MOS 五分制** | ITU-T P.800 | 每个样本独立打分，1-5 离散或 1-5 连续滑块 | 绝对质量评分 |
| **MUSHRA 比较评分** | ITU-R BS.1534 | 同一页面：参考 + 多个条件(0-100 滑块)，含锚点/隐藏参考 | 多系统对比 |
| **ABX/偏好选择** | — | A/B/X 三选一 或 A/B 二选一 | 辨别/偏好 |
| **多维度自定义** | — | 自定义维度名称(自然度/清晰度/…)，每个维度独立打分 | 细粒度诊断 |

每种类型对应一个前端"打分页"组件，后端统一数据模型。

## 三、数据模型

### 3.1 核心实体

```
Experiment（实验）
├── experiment_id: str (uuid)
├── name: str                    # 实验名称
├── type: str                    # "mos" | "mushra" | "abx" | "custom"
├── config: dict                 # 类型特化配置（维度、锚点、随机化等）
├── stimuli: list[Stimulus]      # 刺激音频列表
├── status: str                  # "draft" | "active" | "closed"
├── created_by: str              # 创建者(admin用户)
├── created_at / updated_at
└── result_summary: dict|null    # 汇总统计（自动计算）

Stimulus（刺激音频）
├── stimulus_id: str
├── label: str                   # 条件名（如 "参考"、"系统A"、"锚点3.5k"）
├── role: str                    # "reference" | "condition" | "anchor"
├── audio_path: str              # 音频文件路径
└── group: str|null              # 分组（一个实验可有多组trial）

Session（听音会话）
├── session_id: str (uuid)
├── experiment_id: str
├── listener_id: str             # 听音人标识
├── status: str                  # "in_progress" | "completed"
├── started_at / completed_at
└── answers: list[Answer]

Answer（单次作答）
├── trial_index: int
├── stimulus_id: str
├── score: float|null            # MOS/MUSHRA/自定义维度分值
├── choice: str|null             # ABX: "A"/"B"/"X"/"A=B"
├── dimensions: dict|null        # 多维度: {"自然度":4, "清晰度":3, ...}
├── response_time_ms: int
└── comment: str|null
```

### 3.2 存储方式

沿用 task_store 的每任务一 JSON 模式，目录结构：

```
data/subjective/
├── experiments/
│   ├── {experiment_id}.json          # 实验配置+元数据
│   └── {experiment_id}/
│       ├── stimuli/                  # 刺激音频文件
│       │   ├── ref_original.wav
│       │   ├── system_a.wav
│       │   └── anchor_35.wav
│       └── sessions/
│           ├── {session_id}.json     # 单次听音会话全部作答
│           └── ...
└── results/
    └── {experiment_id}_summary.json  # 汇总统计（按需生成）
```

### 3.3 听音人模型

不引入独立用户注册系统。听音人通过**实验链接**（含 `?token=xxx`）访问打分页面，无需登录。首次打开时输入听音人编号/姓名作为 `listener_id`，后续作答自动绑定。管理员通过 admin 登录创建实验和查看结果。

## 四、API 设计

### 4.1 实验管理（需 admin 认证）

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/subjective/experiments` | 创建实验（含类型、配置、上传刺激音频） |
| GET | `/api/subjective/experiments` | 列出实验（分页） |
| GET | `/api/subjective/experiments/{id}` | 实验详情 |
| PUT | `/api/subjective/experiments/{id}` | 更新实验配置（仅 draft 态） |
| DELETE | `/api/subjective/experiments/{id}` | 删除实验及关联数据 |
| POST | `/api/subjective/experiments/{id}/activate` | 激活实验（draft→active，生成听音链接） |
| POST | `/api/subjective/experiments/{id}/close` | 关闭实验（不再接受新作答） |

### 4.2 听音人作答（无需 admin 认证，通过实验 token 访问）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/subjective/listen/{experiment_id}?token=xxx` | 获取实验信息+刺激列表（含音频URL） |
| POST | `/api/subjective/listen/{experiment_id}/start` | 开始听音会话（返回 session_id） |
| POST | `/api/subjective/listen/{experiment_id}/answer` | 提交单条作答 |
| POST | `/api/subjective/listen/{experiment_id}/finish` | 完成会话 |

### 4.3 音频服务（通过 ?token= 认证，复用现有模式）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/subjective/audio/{experiment_id}/{filename}?token=xxx` | 获取刺激音频流 |

### 4.4 结果分析（需 admin 认证）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/subjective/experiments/{id}/results` | 获取汇总结果（均值/标准差/置信区间/按听音人/按条件） |
| GET | `/api/subjective/experiments/{id}/results/detail` | 获取逐条作答明细 |
| GET | `/api/subjective/experiments/{id}/results/export` | 导出 Excel |

## 五、前端设计

### 5.1 新增 Tab

在现有 "MOS评分" / "参考音频" 旁新增 **"主观评测"** tab，包含三个子视图：

1. **实验管理**（管理员）：创建/编辑/激活/关闭实验，查看结果
2. **听音打分**（听音人）：通过实验链接进入，打分交互界面
3. **结果分析**（管理员）：可视化图表

### 5.2 打分交互组件

**MOS 五分制**：
- 播放音频 → 5 个按钮（1-5，附标签：差/较差/一般/较好/优）或连续滑块
- 逐条呈现，可回放

**MUSHRA 比较评分**：
- 上方：参考音频播放按钮
- 下方：多个条件音频（0-100 垂直滑块并排）
- 条件名默认隐藏（盲测），可配 `showConditionNames`
- 支持循环播放、波形显示

**ABX/偏好选择**：
- 播放 A/B（和 X）→ 选择按钮
- 支持 forced/unforced（"无法区分"选项）

**多维度自定义**：
- 播放音频 → 多个维度各自独立打分（滑块/按钮）
- 维度名称和刻度由实验配置定义

### 5.3 结果可视化

- **箱线图**：每个条件/系统的得分分布（中位数/四分位/离群值）
- **均值+误差条**：95% 置信区间
- **听音人一致性**：每个听音人的评分均值/标准差，检测异常听音人
- **MUSHRA 特有**：参考 vs 隐藏参考得分对比（听音人质量校验）
- **条件对比热力图**：多系统两两对比

使用 Chart.js（轻量，CDN 引入，无需构建）。

## 六、关键设计决策

### 6.1 随机化与盲测

- **MUSHRA**：条件呈现顺序 Fisher-Yates 随机化（每个听音人不同），条件名默认隐藏
- **MOS**：音频呈现顺序随机化
- **ABX**：A/B 位置随机化
- 实验配置中 `randomize: true/false` 控制

### 6.2 实验配置 schema（存入 experiment.config）

```yaml
# MOS 类型
type: mos
scale: continuous        # continuous | discrete
range: [1, 5]           # 评分范围
randomize: true
show_waveform: false

# MUSHRA 类型
type: mushra
scale: [0, 100]
randomize: true
show_condition_names: false
create_anchor_35: false
create_anchor_70: false
show_waveform: true

# ABX 类型
type: abx
mode: abx               # abx | ab | preference
unforced: "无法区分"      # null=forced, string=额外选项标签

# 多维度自定义
type: custom
dimensions:
  - name: 自然度
    range: [1, 5]
  - name: 清晰度
    range: [1, 5]
  - name: 噪声程度
    range: [1, 5]
randomize: true
```

### 6.3 结果统计

完成后自动计算：
- 每条件/系统：均值、标准差、95%CI、中位数、最小/最大
- 按听音人：个人均值、标准差、完成trial数
- MUSHRA 特有：隐藏参考得分均值（应接近100，否则该听音人数据可疑）
- 异常检测：Z-score > 2 的听音人标记

## 七、文件结构

```
backend/app/
├── api/
│   └── subjective.py          # 新增路由（实验管理+听音+结果）
├── core/
│   └── subjective_store.py    # 实验数据持久化（JSON文件模式）
├── main.py                    # 注册新 router

frontend/static/
├── js/
│   └── app.js                 # 扩展：主观评测 tab + 交互组件
├── css/
│   └── app.css                # 扩展：打分页样式
└── index.html                 # 扩展：新 tab pane

data/subjective/               # 新增数据目录
```

## 八、实施步骤

1. **后端数据层**：`subjective_store.py`（实验 CRUD + 会话作答 + 结果汇总）
2. **后端 API**：`subjective.py`（实验管理 + 听音作答 + 音频服务 + 结果分析）
3. **前端实验管理页**：创建实验表单（选类型、配维度、上传音频）
4. **前端打分交互**：4 种打分类型组件 + 音频播放
5. **前端结果分析**：汇总统计 + Chart.js 图表
6. **集成测试**：端到端走通创建→激活→打分→查看结果

## 九、已确认的关键决策

- **听音人模式**：免登录 + 实验链接 token（不引入注册系统）
- **MOS 刻度**：离散五分制（1-5 按钮 + 标签 差/较差/一般/较好/优）
- **图表库**：Chart.js（CDN 引入，无构建）

## 十、与现有系统的关系

- **认证**：复用现有 JWT + OAuth2（管理员操作），听音人免登录
- **音频服务**：复用 `?token=` 模式（现有 mos.py/audio 和 reference_audio 已有）
- **持久化**：复用 task_store 的 JSON 文件模式
- **配置**：config.yaml 新增 `paths.subjective_dir`（默认 `./data/subjective`）
- **前端**：在现有 Bootstrap tabs 体系内新增 tab
