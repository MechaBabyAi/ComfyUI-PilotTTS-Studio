# ComfyUI-PilotTTS-Studio

自包含 ComfyUI 扩展：代码在 `runtime/`，模型在 `Comfy_Models/pilottts/`（自动识别，无需手填路径）。

## 目录结构

```
ComfyUI-PilotTTS-Studio/
├── nodes.py / paths.py
├── runtime/                 ← 推理代码与资源
│   ├── pilot_voice/
│   ├── third_party/
│   ├── tokenizer/
│   ├── configs/
│   ├── voices/              ← 音色库（*.wav）
│   └── assert/              ← 默认 prompt.wav
└── workflows/

G:\newlingie\Comfy_Models\pilottts\   ← 模型权重（与 ComfyUI models_dir 一致）
├── pilot_tts.pt
├── pilot_tts_instruct.pt
├── Qwen3-0.6B/
├── w2v-bert-2.0/
└── Fun-CosyVoice3-0.5B/
```

## 节点

| 节点 | 对应 Studio 功能 |
|------|------------------|
| **Load Engines** | 加载 base + instruct 双引擎 |
| **风格控制** | 右侧「风格控制」面板：情感包裹 + 副语言插入 |
| **片段情感包裹** | 选中文字后点情感 chip（指定片段加标签） |
| **Synthesize** | 合成语音，自动分句、自动路由 base/instruct |
| **Voice Path** | 输出 `runtime/voices/` 下音色路径 |

## 风格控制 → 工作流对照

Studio Web 界面两种操作，在 ComfyUI 中这样实现：

### 1. 情感（整段包裹）

Web：选中文字 → 点「高兴」「难过」等 chip → 插入 `<|happy|>…<|/happy|>`

工作流：**风格控制** 节点 → `emotion_wrap` 下拉选「高兴|happy」等。

整段文本会被包裹。若只给**某一句/词**加情感，用 **片段情感包裹** 节点，或直接在文本框手写标签：

```
第一段普通，<|sad|>第二段难过<|/sad|>，第三段普通。
```

### 2. 副语言（光标处插入）

Web：光标位置 → 点「笑」「叹气」等 → 插入 `<|LAUGH|>`

工作流：**风格控制** → `para_tag` 选「笑|LAUGH」，`para_position` 选「句首/句末」。

句中任意位置插入请直接写在文本里，例如：

```
太好笑了<|LAUGH|>我真忍不住。
```

### 3. 笑着说 / 哭着说

对应 `emotion_wrap` 中的「笑着说|LAUGH_SPAN」「哭着说|CRY_SPAN」（成对包裹标签）。

### 4. 自动模型路由

文本含任意 `<|…|>` 标签 → 自动走 **instruct** 模型；纯文本 → **base** 模型。与 Studio 一致。

## 工作流示例

导入 `workflows/pilottts_studio_basic_workflow.json`：

```
Load Engines → Synthesize
风格控制（文本+情感+副语言）→ Synthesize.text
Synthesize.audio → PreviewAudio
```

音色在 Synthesize 的 `voice_name` 下拉选择（扫描 `runtime/voices/`）。

## 依赖

ComfyUI Python 环境需已安装：`torch`, `torchaudio`, `transformers`, `onnxruntime-gpu`, `hyperpyyaml`, `wetext`, `inflect`, `conformer`, `lightning`, `pyworld`, `x-transformers`, `pypinyin`, `pyarrow`, `soundfile`

## 首次部署说明

- 模型目录通过目录联接指向原 Studio `model_assets`（不占双倍磁盘）。若要物理复制，把 `model_assets` 内容拷到 `Comfy_Models/pilottts/` 即可。
- 新增音色：把参考 wav 放入 `runtime/voices/`，重启 ComfyUI 或刷新节点后下拉会出现。
