# ASR Dashboard

<div align="center">

**🎤 专业的多模型语音识别应用 | Professional Multi-Model Speech Recognition Application**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyQt6](https://img.shields.io/badge/PyQt6-6.0+-green.svg)](https://www.riverbankcomputing.com/software/pyqt/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](#english) | [中文](#中文)

</div>

---

## 中文

### 📖 简介

ASR Dashboard 是一个功能强大的语音识别桌面应用，支持多种本地和云端 ASR 模型，提供完整的音频处理、说话人分离、实时流式输出等功能。采用现代化的 Fluent Design UI，支持批量处理和多种导出格式。

### ✨ 核心特性

#### 🤖 多模型支持

**本地模型：**
- ✅ **WhisperX** - OpenAI Whisper + Faster-Whisper，支持99+语言，高精度
- ✅ **FunASR (Paraformer)** - 阿里达摩院，中文优化，速度快
- ✅ **SenseVoice** - 多语言支持，带情感识别
- ✅ **Whisper (PyTorch)** - 标准Whisper，兼容ROCm/AMD GPU

**云端API：**
- ✅ **OpenAI Whisper API** - 官方API，高精度
- ✅ **Groq Whisper API** - 超高速LPU推理
- ✅ **Azure OpenAI** - 企业级服务
- ✅ **自定义HTTP API** - 支持自建服务

#### 🎯 高级功能

##### 📊 智能音频分段
- **Hybrid (混合)** - 固定时长 + VAD边界检测，推荐使用
- **VAD** - 基于语音活动检测的智能分割
- **Duration (固定时长)** - 按时间间隔分段
- **独立分段进度条** - 实时显示分段进度
- **控制台详细日志** - 显示使用的分段策略和参数

##### 👥 多后端说话人分离
- **Transformers ECAPA** - 使用 HuggingFace Transformers，PyTorch 2.9+ 兼容 ⭐推荐
- **SpeechBrain** - ECAPA-TDNN，完全开源 (⚠️ 不兼容 PyTorch 2.9+)
- **Resemblyzer** - 轻量级，d-vector嵌入
- **Pyannote** - 最先进，需HuggingFace Token (⚠️ 不兼容 PyTorch 2.9+)
- **Simple** - MFCC+聚类，无ML依赖

##### ⏱️ 详细时间记录
- ✅ 模型加载时间
- ✅ 音频分段时间
- ✅ 转录处理时间
- ✅ 说话人分离时间
- ✅ 应用启动/运行时间统计
- ✅ 智能时间格式化 (ms/s/m/h)

##### 🔄 实时流式输出
- ✅ 边转录边写入文件
- ✅ 防止程序崩溃时数据丢失
- ✅ 支持TXT/SRT/VTT/JSON格式
- ✅ 实时查看处理进度

##### 📁 批量处理
- ✅ 文件夹批量转录
- ✅ 保留目录结构
- ✅ 断点续传支持
- ✅ 批量导出多种格式

##### 🎨 文本后处理
- ✅ 智能合并分段为连贯句子
- ✅ 自动标点符号优化
- ✅ 语义分段
- ✅ 说话人标签保留

#### 🖥️ 全面的GPU支持

| 硬件 | 后端 | 状态 |
|------|------|------|
| NVIDIA GPU | CUDA | ✅ 完全支持 |
| AMD GPU | ROCm | ✅ 完全支持 |
| Intel GPU (Arc/Xe) | XPU | ✅ 完全支持 |
| Any GPU (Windows) | DirectML | ✅ 完全支持 |
| CPU | CPU | ✅ 完全支持 |

**自动设备检测** - 应用自动检测并使用最佳加速后端

#### 🌍 多语言支持

- 🇨🇳 中文 (zh)
- 🇺🇸 英文 (en)
- 🇯🇵 日文 (ja)
- 🇰🇷 韩文 (ko)
- 🌐 99+ 语言 (Whisper模型)
- 🔍 自动语言检测

#### 📤 导出格式

- 📝 **TXT** - 纯文本
- 🎬 **SRT** - 标准字幕格式
- 🎞️ **VTT** - WebVTT字幕
- 💾 **JSON** - 完整元数据
- 🎨 **ASS/SSA** - 高级字幕

**自动保存** - 转录完成自动保存到 `output` 文件夹

#### 🎵 音频处理

- ✅ 视频转音频提取 (FFmpeg)
- ✅ 人声分离 (Demucs) - 移除背景音乐
- ✅ 降噪处理
- ✅ 多格式支持 (MP3/WAV/FLAC/M4A/MP4/MKV/AVI/MOV等)
- ✅ 单声道/立体声转换

### 🚀 快速开始

#### 系统要求

- **Python**: 3.10 或更高版本
- **FFmpeg**: 必须安装（用于音视频处理）
- **GPU**: 推荐但非必需，CPU也能运行
- **内存**: 推荐 8GB+ (本地模型)

#### 安装步骤

##### 1. 安装FFmpeg

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows (Chocolatey)
choco install ffmpeg

# Windows (Winget)
winget install FFmpeg
```

##### 2. 克隆项目

```bash
git clone https://github.com/yourusername/Asr-dashboard.git
cd Asr-dashboard
```

##### 3. 安装PyTorch (根据你的硬件)

```bash
# NVIDIA CUDA (默认)
pip install torch torchvision torchaudio

# AMD ROCm (Linux) - 推荐
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.0

# AMD ROCm (Windows) - 使用预编译wheel
# 参考 requirements_amdtorch.txt

# Intel XPU (Arc/Xe GPU)
pip install torch torchvision torchaudio
pip install intel-extension-for-pytorch

# DirectML (Windows - 任何GPU)
pip install torch torchvision torchaudio
pip install torch-directml

# 仅CPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

##### 4. 安装依赖

```bash
# 标准安装
pip install -r requirements.txt

# DirectML (Windows)
pip install -r requirements_directml.txt

# AMD ROCm (Windows)
pip install -r requirements_amdtorch.txt
```

##### 5. 配置文件

```bash
# 复制示例配置
cp config.example.yaml config.yaml

# 编辑配置文件（可选）
# 如需使用API或特定功能，编辑 config.yaml
```

##### 6. 运行应用

```bash
python main.py
```

### 📖 使用指南

#### 基本流程

1. **选择文件**
   - 点击"选择文件"按钮
   - 或直接拖放文件到界面
   - 支持音频和视频文件

2. **选择模型**
   - **本地模型**: 需要GPU（推荐）或CPU
   - **API模型**: 无需GPU，需要API密钥

3. **配置选项**
   - 语言: 自动检测或手动选择
   - 说话人分离: 需要时启用
   - 文本合并: 优化输出可读性
   - 流式输出: 防止数据丢失

4. **开始转录**
   - 点击"开始转录"
   - 查看实时进度
   - 等待完成

5. **查看结果**
   - 自动切换到结果页面
   - 查看转录文本和时间轴
   - 文件自动保存到 `output` 文件夹

6. **导出（可选）**
   - 结果已自动保存
   - 可手动导出到其他位置
   - 支持多种格式

#### 批量处理

1. 点击"选择文件夹"
2. 选择包含音视频文件的文件夹
3. 配置选项
4. 点击"开始转录"
5. 所有文件按顺序处理
6. 结果保存到 `output` 文件夹，保留目录结构

#### 输出位置

**所有转录结果自动保存到：**
```
项目根目录/output/
```

**单文件模式：**
```
output/
├── 文件名.srt
├── 文件名.txt
└── 文件名.json
```

**批量模式（保留结构）：**
```
output/
└── 子文件夹/
    ├── 文件1.srt
    ├── 文件1.txt
    ├── 文件2.srt
    └── 文件2.txt
```

### ⚙️ 配置说明

所有设置保存在项目根目录的 `config.yaml` 文件中。

#### API密钥配置

```yaml
api_keys:
  openai_api_key: "sk-your-key-here"
  groq_api_key: "gsk_your-key-here"
  azure_api_key: ""
  azure_endpoint: ""
  huggingface_token: ""  # Pyannote说话人分离需要
```

#### 模型配置

```yaml
models:
  default_model: "whisperx-large-v3"
  
  whisper:
    model_size: "large-v3"  # tiny/base/small/medium/large-v2/large-v3
    device: "auto"  # auto/cuda/cpu
    compute_type: "auto"  # auto/float16/int8/float32
    batch_size: 16
    beam_size: 5
    vad_filter: true
  
  funasr:
    model_type: "paraformer"
    enable_punctuation: true
    enable_vad: true
  
  sensevoice:
    model_variant: "small"
    keep_emotions: true
    keep_events: true
```

#### 音频分段配置

```yaml
audio:
  sample_rate: 16000
  mono: true
  
  segmentation:
    strategy: "hybrid"  # hybrid/vad/duration
    target_duration: 30.0
    min_segment_length: 5.0
    max_segment_length: 60.0
    silence_threshold: -40.0
    min_silence_duration: 0.3
```

#### 说话人分离配置

```yaml
diarization:
  default_backend: "auto"  # auto/transformers_ecapa/speechbrain/resemblyzer/pyannote/simple
  max_speakers: 10
  merge_gap_threshold: 0.5
```

> **注意**: PyTorch 2.9+ 用户建议使用 `transformers_ecapa` 或 `resemblyzer`，因为 `speechbrain` 和 `pyannote` 存在兼容性问题。

#### 输出配置

```yaml
output:
  output_dir: "output"
  default_format: "srt"
  auto_save: true
  include_speakers: true
```

完整配置选项请参考 `config.example.yaml`。

### 📊 模型对比

| 模型 | 语言 | 速度 | 精度 | 显存 | 推荐场景 |
|------|------|------|------|------|----------|
| WhisperX Large-v3 | 99+ | 中等 | 极高 | ~6GB | 多语言高精度 |
| WhisperX Medium | 99+ | 快 | 高 | ~3GB | 平衡性能 |
| WhisperX Small | 99+ | 很快 | 中等 | ~1GB | 快速转录 |
| FunASR Paraformer | 中英 | 很快 | 极高(中文) | ~2GB | 中文优化 |
| SenseVoice Small | 中英日韩 | 快 | 高 | ~1GB | 多语言+情感 |
| OpenAI API | 99+ | 取决网络 | 极高 | 无 | 无GPU场景 |
| Groq API | 99+ | 极快 | 极高 | 无 | 快速+无GPU |

### 🎯 说话人分离对比

| 后端 | 开源 | API密钥 | 精度 | 速度 | PyTorch 2.9+ | 推荐指数 |
|------|------|---------|------|------|--------------|----------|
| Transformers ECAPA | ✅ | ❌ | 优秀 | 中等 | ✅ 兼容 | ⭐⭐⭐⭐⭐ |
| SpeechBrain | ✅ | ❌ | 优秀 | 中等 | ❌ 不兼容 | ⭐⭐⭐⭐ |
| Resemblyzer | ✅ | ❌ | 良好 | 快 | ✅ 兼容 | ⭐⭐⭐⭐ |
| Pyannote | ✅ | ⚠️ HF Token | 极佳 | 中等 | ❌ 不兼容 | ⭐⭐⭐⭐ |
| Simple | ✅ | ❌ | 基础 | 快 | ✅ 兼容 | ⭐⭐⭐ |

> **PyTorch 2.9+ 用户注意**: SpeechBrain 和 Pyannote 因依赖已废弃的 torchaudio API 而无法使用。推荐使用 **Transformers ECAPA** 或 **Resemblyzer**。

### 🐛 故障排除

#### CUDA内存不足
```bash
# 解决方案：
# 1. 使用更小的模型 (medium/small)
# 2. 减小batch_size
# 3. 使用CPU模式
# 4. 使用远程API
```

#### AMD GPU (ROCm) 问题
```bash
# 确保安装ROCm版本的PyTorch
pip install torch --index-url https://download.pytorch.org/whl/rocm6.0

# 检查ROCm驱动
rocminfo

# 启动应用查看GPU状态
python main.py

# 某些老GPU可能需要设置环境变量
export HSA_OVERRIDE_GFX_VERSION=10.3.0
```

#### Intel XPU 问题
```bash
# 安装Intel扩展
pip install intel-extension-for-pytorch

# 检查XPU可用性
python -c "import torch; import intel_extension_for_pytorch; print(torch.xpu.is_available())"

# 确保驱动最新
# Arc GPU需要最新Intel驱动
```

#### DirectML (Windows) 问题
```bash
# 安装DirectML
pip install torch-directml

# 更新GPU驱动到最新版本
# DirectML支持大多数Windows GPU (Intel/AMD/NVIDIA)
```

#### FFmpeg未找到
```bash
# 安装FFmpeg并添加到PATH
# 验证安装
ffmpeg -version

# Linux
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
choco install ffmpeg
# 或
winget install FFmpeg
```

#### 说话人分离不工作
```bash
# PyTorch 2.9+ 推荐方案：

# 方案1: Transformers ECAPA (推荐，自动选择)
# 需要 transformers >= 4.35.0
pip install transformers>=4.35.0

# 方案2: Resemblyzer (轻量级备选)
pip install resemblyzer spectralcluster

# 旧版 PyTorch 可用方案：

# SpeechBrain (需要 torchaudio < 2.9)
pip install speechbrain

# Pyannote (需要HF Token + torchaudio < 2.9)
# 1. 在 https://huggingface.co 注册
# 2. 接受模型条款
# 3. 在config.yaml设置token
```

#### 输出文件找不到
```
✅ 所有转录结果自动保存到项目根目录的 output 文件夹
✅ 控制台会打印完整保存路径
✅ UI通知会显示保存位置
```

### 📁 项目结构

```
Asr-dashboard/
├── main.py                      # 应用入口
├── requirements.txt             # Python依赖
├── requirements_directml.txt    # DirectML依赖
├── requirements_amdtorch.txt    # AMD ROCm依赖
├── config.example.yaml          # 配置示例
├── config.yaml                  # 用户配置（勿提交）
├── README.md                    # 本文档
├── output/                      # 输出文件夹（自动创建）
└── src/
    ├── app_controller.py        # 应用控制器
    ├── core/
    │   ├── audio_processor.py   # 音频处理与分段
    │   ├── diarization.py       # 多后端说话人分离
    │   └── task_manager.py      # 异步任务管理
    ├── models/
    │   ├── base_asr.py          # ASR基类
    │   ├── whisperx_model.py    # WhisperX模型
    │   ├── whisper_model.py     # 标准Whisper (ROCm兼容)
    │   ├── funasr_model.py      # FunASR/Paraformer
    │   ├── sensevoice_model.py  # SenseVoice模型
    │   └── remote_api.py        # 远程API适配器
    ├── ui/
    │   ├── main_window.py       # 主窗口
    │   ├── transcription_view.py # 结果显示
    │   ├── task_list_widget.py  # 任务历史
    │   └── settings_dialog.py   # 设置对话框
    └── utils/
        ├── config.py            # 配置管理
        ├── device.py            # 设备检测
        ├── export.py            # 导出工具
        └── text_processor.py    # 文本后处理
```

### 🔧 开发相关

#### 运行测试

```bash
python run_tests.py
```

#### 依赖更新

```bash
pip install --upgrade -r requirements.txt
```

### 📝 更新日志

#### v0.2.0 (2025-12-31)

**新增功能：**
- ✅ 详细的处理时间记录和统计
- ✅ 独立的音频分段进度条
- ✅ 单文件自动保存到output文件夹
- ✅ 安全的StateToolTip关闭机制
- ✅ FunASR错误处理优化
- ✅ 控制台分段策略详细日志

**修复问题：**
- ✅ 修复右上角提示不消失的问题
- ✅ 修复StateToolTip RuntimeError
- ✅ 修复FunASR tensor类型错误
- ✅ 修复FunASR diarization模型未注册问题
- ✅ 修复SenseVoice Large模型不可用问题

**文档：**
- ✅ 完整的功能文档
- ✅ 详细的故障排除指南
- ✅ 多个修复说明文档

#### v0.1.0 (Initial Release)

- 基础ASR功能
- 多模型支持
- 说话人分离
- 批量处理

### 🤝 贡献

欢迎提交Issue和Pull Request！

### 📄 许可证

MIT License

### 🙏 致谢

本项目使用了以下优秀的开源项目：
- [OpenAI Whisper](https://github.com/openai/whisper)
- [Faster Whisper](https://github.com/guillaumekln/faster-whisper)
- [WhisperX](https://github.com/m-bain/whisperX)
- [FunASR](https://github.com/alibaba-damo-academy/FunASR)
- [SpeechBrain](https://github.com/speechbrain/speechbrain)
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/)
- [PyQt-Fluent-Widgets](https://github.com/zhiyiYo/PyQt-Fluent-Widgets)

---

## English

### 📖 Introduction

ASR Dashboard is a powerful desktop application for speech recognition, supporting multiple local and cloud-based ASR models, with complete audio processing, speaker diarization, real-time streaming output, and more. Features a modern Fluent Design UI with batch processing and various export formats.

### ✨ Key Features

#### 🤖 Multi-Model Support

**Local Models:**
- ✅ **WhisperX** - OpenAI Whisper + Faster-Whisper, 99+ languages, high accuracy
- ✅ **FunASR (Paraformer)** - Alibaba DAMO, Chinese-optimized, fast
- ✅ **SenseVoice** - Multi-language with emotion recognition
- ✅ **Whisper (PyTorch)** - Standard Whisper, ROCm/AMD GPU compatible

**Cloud APIs:**
- ✅ **OpenAI Whisper API** - Official API, high accuracy
- ✅ **Groq Whisper API** - Ultra-fast LPU inference
- ✅ **Azure OpenAI** - Enterprise service
- ✅ **Custom HTTP API** - Self-hosted support

#### 🎯 Advanced Features

##### 📊 Smart Audio Segmentation
- **Hybrid** - Fixed duration + VAD boundary detection (Recommended)
- **VAD** - Voice Activity Detection based splitting
- **Duration** - Fixed time interval segmentation
- **Independent Progress Bar** - Real-time segmentation progress
- **Detailed Console Logs** - Show strategy and parameters

##### 👥 Multi-Backend Speaker Diarization
- **Transformers ECAPA** - HuggingFace Transformers, PyTorch 2.9+ compatible ⭐Recommended
- **SpeechBrain** - ECAPA-TDNN, fully open-source (⚠️ Incompatible with PyTorch 2.9+)
- **Resemblyzer** - Lightweight, d-vector embeddings
- **Pyannote** - State-of-the-art, requires HuggingFace token (⚠️ Incompatible with PyTorch 2.9+)
- **Simple** - MFCC + clustering, no ML dependencies

##### ⏱️ Detailed Timing Statistics
- ✅ Model loading time
- ✅ Audio segmentation time
- ✅ Transcription processing time
- ✅ Speaker diarization time
- ✅ Application startup/runtime stats
- ✅ Smart time formatting (ms/s/m/h)

##### 🔄 Real-time Streaming Output
- ✅ Write to file while transcribing
- ✅ Prevent data loss on crash
- ✅ Support TXT/SRT/VTT/JSON formats
- ✅ Real-time progress viewing

##### 📁 Batch Processing
- ✅ Folder batch transcription
- ✅ Preserve directory structure
- ✅ Resume support
- ✅ Batch export multiple formats

##### 🎨 Text Post-processing
- ✅ Smart merge segments into coherent sentences
- ✅ Auto punctuation optimization
- ✅ Semantic segmentation
- ✅ Speaker label preservation

#### 🖥️ Comprehensive GPU Support

| Hardware | Backend | Status |
|----------|---------|--------|
| NVIDIA GPU | CUDA | ✅ Fully Supported |
| AMD GPU | ROCm | ✅ Fully Supported |
| Intel GPU (Arc/Xe) | XPU | ✅ Fully Supported |
| Any GPU (Windows) | DirectML | ✅ Fully Supported |
| CPU | CPU | ✅ Fully Supported |

**Auto Device Detection** - Automatically detects and uses best acceleration backend

#### 🌍 Multi-Language Support

- 🇨🇳 Chinese (zh)
- 🇺🇸 English (en)
- 🇯🇵 Japanese (ja)
- 🇰🇷 Korean (ko)
- 🌐 99+ Languages (Whisper models)
- 🔍 Auto language detection

#### 📤 Export Formats

- 📝 **TXT** - Plain text
- 🎬 **SRT** - Standard subtitle
- 🎞️ **VTT** - WebVTT subtitle
- 💾 **JSON** - Full metadata
- 🎨 **ASS/SSA** - Advanced subtitle

**Auto-save** - Results automatically saved to `output` folder

#### 🎵 Audio Processing

- ✅ Video to audio extraction (FFmpeg)
- ✅ Vocal separation (Demucs) - Remove background music
- ✅ Noise reduction
- ✅ Multi-format support (MP3/WAV/FLAC/M4A/MP4/MKV/AVI/MOV etc.)
- ✅ Mono/Stereo conversion

### 🚀 Quick Start

#### System Requirements

- **Python**: 3.10 or higher
- **FFmpeg**: Required (for audio/video processing)
- **GPU**: Recommended but optional, CPU also works
- **RAM**: 8GB+ recommended (for local models)

#### Installation

##### 1. Install FFmpeg

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows (Chocolatey)
choco install ffmpeg

# Windows (Winget)
winget install FFmpeg
```

##### 2. Clone Repository

```bash
git clone https://github.com/yourusername/Asr-dashboard.git
cd Asr-dashboard
```

##### 3. Install PyTorch (based on your hardware)

```bash
# NVIDIA CUDA (default)
pip install torch torchvision torchaudio

# AMD ROCm (Linux) - Recommended
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.0

# AMD ROCm (Windows) - Use pre-built wheels
# See requirements_amdtorch.txt

# Intel XPU (Arc/Xe GPU)
pip install torch torchvision torchaudio
pip install intel-extension-for-pytorch

# DirectML (Windows - Any GPU)
pip install torch torchvision torchaudio
pip install torch-directml

# CPU only
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

##### 4. Install Dependencies

```bash
# Standard installation
pip install -r requirements.txt

# DirectML (Windows)
pip install -r requirements_directml.txt

# AMD ROCm (Windows)
pip install -r requirements_amdtorch.txt
```

##### 5. Configuration

```bash
# Copy example config
cp config.example.yaml config.yaml

# Edit config (optional)
# Edit config.yaml if you need to use APIs or specific features
```

##### 6. Run Application

```bash
python main.py
```

### 📖 Usage Guide

#### Basic Workflow

1. **Select File**
   - Click "Browse..." button
   - Or drag & drop file to interface
   - Support audio and video files

2. **Choose Model**
   - **Local Models**: Require GPU (recommended) or CPU
   - **API Models**: No GPU needed, require API key

3. **Configure Options**
   - Language: Auto-detect or manual selection
   - Speaker Diarization: Enable when needed
   - Text Merging: Optimize output readability
   - Streaming Output: Prevent data loss

4. **Start Transcription**
   - Click "Start Transcription"
   - View real-time progress
   - Wait for completion

5. **View Results**
   - Auto-switch to results page
   - View transcription and timeline
   - Files auto-saved to `output` folder

6. **Export (Optional)**
   - Results already auto-saved
   - Can manually export to other locations
   - Support multiple formats

#### Batch Processing

1. Click "Select Folder"
2. Choose folder with audio/video files
3. Configure options
4. Click "Start Transcription"
5. All files processed in sequence
6. Results saved to `output` folder, preserving directory structure

#### Output Location

**All transcription results auto-saved to:**
```
Project_Root/output/
```

**Single File Mode:**
```
output/
├── filename.srt
├── filename.txt
└── filename.json
```

**Batch Mode (preserves structure):**
```
output/
└── subfolder/
    ├── file1.srt
    ├── file1.txt
    ├── file2.srt
    └── file2.txt
```

### 📊 Model Comparison

| Model | Languages | Speed | Accuracy | VRAM | Use Case |
|-------|-----------|-------|----------|------|----------|
| WhisperX Large-v3 | 99+ | Medium | Excellent | ~6GB | Multi-lang high accuracy |
| WhisperX Medium | 99+ | Fast | Good | ~3GB | Balanced performance |
| WhisperX Small | 99+ | Very Fast | Fair | ~1GB | Quick transcription |
| FunASR Paraformer | zh/en | Very Fast | Excellent(zh) | ~2GB | Chinese optimized |
| SenseVoice Small | zh/en/ja/ko | Fast | Good | ~1GB | Multi-lang + emotion |
| OpenAI API | 99+ | Network dep. | Excellent | None | No GPU scenario |
| Groq API | 99+ | Very Fast | Excellent | None | Fast + No GPU |

### 🐛 Troubleshooting

#### CUDA Out of Memory
```bash
# Solutions:
# 1. Use smaller model (medium/small)
# 2. Reduce batch_size
# 3. Use CPU mode
# 4. Use remote API
```

#### FFmpeg Not Found
```bash
# Install FFmpeg and add to PATH
# Verify installation
ffmpeg -version

# Linux
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
choco install ffmpeg
# or
winget install FFmpeg
```

#### Speaker Diarization Not Working
```bash
# PyTorch 2.9+ Recommended Solutions:

# Option 1: Transformers ECAPA (Recommended, auto-selected)
# Requires transformers >= 4.35.0
pip install transformers>=4.35.0

# Option 2: Resemblyzer (Lightweight alternative)
pip install resemblyzer spectralcluster

# For older PyTorch versions:

# SpeechBrain (requires torchaudio < 2.9)
pip install speechbrain

# Pyannote (requires HF Token + torchaudio < 2.9)
# 1. Register at https://huggingface.co
# 2. Accept model terms
# 3. Set token in config.yaml
```

#### Output Files Not Found
```
✅ All transcription results auto-saved to output folder in project root
✅ Console prints full save path
✅ UI notification shows save location
```

### 📄 License

MIT License

### 🙏 Acknowledgments

This project uses the following excellent open-source projects:
- [OpenAI Whisper](https://github.com/openai/whisper)
- [Faster Whisper](https://github.com/guillaumekln/faster-whisper)
- [WhisperX](https://github.com/m-bain/whisperX)
- [FunASR](https://github.com/alibaba-damo-academy/FunASR)
- [HuggingFace Transformers](https://github.com/huggingface/transformers)
- [SpeechBrain](https://github.com/speechbrain/speechbrain)
- [Resemblyzer](https://github.com/resemble-ai/Resemblyzer)
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/)
- [PyQt-Fluent-Widgets](https://github.com/zhiyiYo/PyQt-Fluent-Widgets)

---

<div align="center">

**Made with ❤️ by ASR Dashboard Team**

[⬆ Back to Top](#asr-dashboard)

</div>

