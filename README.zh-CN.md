# Y.purity Harmony Studio

**从一段单声部旋律到多声部和声——联合编排、交互微调，全程本地运行。**

[English](README.md) · [简体中文](README.zh-CN.md)

Harmony Studio 是一个纯本地运行的 AI 和声编排与多轨试听系统。支持直接上传 MP3、WAV、MP4 音乐视频或 MIDI 主旋律：系统会自动分离人声、用神经网络提取稳定主旋律并支持你在钢琴卷帘上手动微调，随后通过联合多声部动态规划生成和声，在多轨 Studio 里自由 Solo / Mute / 调音量并导出分轨或合并的 MIDI 与 WAV——使用过程不调用云端大模型，**0 token 消耗**。

**音视频 / MIDI 输入 → 人声分离 → 神经网络旋律提取 + 手动校对 → 联合多声部 DP 和声 → 多轨混音导出。**

---

## 效果试听（Demo）

[`demos/`](demos/) 目录中仅保留**干人声**与**生成和声版**作为效果展示（出于版权尊重，不包含原曲伴奏音频）：

- **干人声（输入）**：[`demos/dry_vocal.wav`](demos/dry_vocal.wav)
- **和声版（输出）**：[`demos/harmony_mix.wav`](demos/harmony_mix.wav)

*注：当前试听基于 Phase 3A 免训练共振峰保留和声器；个人声音模型训练规划见下方 Phase 3B。*

---

## 核心设计

| 模块 | 实现方式 | 实际价值 |
| :--- | :--- | :--- |
| 统一 `MelodyData` | 将 MIDI（含曲中变速 `set_tempo` 积分）与音视频提取出的音符统一成同一套数据结构。 | 上游输入格式扩展不影响下游调性分析、和声引擎、合成器与前端。 |
| 三种和弦模式 | 支持 `Auto`（Viterbi 功能和声推断）、`Manual`（手动输入）与 `AI + Override`（逐小节改写）。 | 单声部旋律无法唯一确定原曲和弦，把最终决定权留给使用者。 |
| 联合多声部 DP | 对所有和声声部组合 $(h_1, \dots, h_K)$ 做联合 Viterbi 动态规划，而非逐轨独立优化。 | 避免机械平行三度，覆盖全部声部对的平行五八度与声部交叉约束，并将同音高和声连音延留为平滑线条。 |
| 交互式主旋律校对 | Demucs (`htdemucs`) 分离人声 + TorchCREPE 神经 F0 提取 + 调性去飞音，并提供可拖拽试听的 Piano Roll 编辑器。 | 真实演唱的自动转 MIDI 很难 100% 无误，手动拖改几个飞音即可保证和声输入完全准确。 |
| 可插拔 `BaseSynthesizer` | 内置 **Real Voice Harmonizer**（共振峰保留移调）、**Vocal Choir + 音色包络匹配** 与 **Acoustic Piano DSP**。 | 钢琴看音准、真实人声听和声效果，后续接入训练好的歌声模型无需改动和声引擎。 |
| 纯本地算力 | 全链路跑在本机 CPU 上（Demucs 等权重默认存至 E 盘 `E:\harmony_models`）。 | 隐私录音不出本地、无 API 费用、断网可用。 |

---

## 音乐质量基准测试

自动化单元测试与 5 类音乐质量基准测试（`pytest backend/tests -v`，18 项全部通过）：

| 测试案例 | 检测调性 | 和弦进行 | 平行五/八度 | 声部交叉 | 和弦贴合度 | 平均声部步进 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| C 大调简单旋律（Pop） | C major | `C, F, G7, C` | `0 / 0` | `0` | `100%` | `1.00 半音` |
| A 小调旋律（Pop） | A minor | `Am, Dm, E7, Am` | `0 / 0` | `0` | `100%` | `1.25 半音` |
| 流行进行（Classical） | C major | `C, G, Am, F` | `0 / 0` | `0` | `100%` | `0.77 半音` |
| 大音程跳跃（Pop） | C major | `C, Am, F, G` | `0 / 0` | `0` | `100%` | `1.63 半音` |
| 流行进行（Jazz） | C major | `C, G, Am, F` | `0 / 0` | `0` | `100%` | `0.63 半音` |

---

## 本地运行

### 1. 安装后端依赖（Python 3.10–3.13）
```bash
python -m venv backend/.venv
backend/.venv/Scripts/pip install --no-cache-dir -r backend/requirements.txt
# 如需完整歌曲人声分离与神经网络旋律提取：
backend/.venv/Scripts/pip install --no-cache-dir demucs torchcrepe
```

### 2. 构建前端（Node 18+）
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. 启动服务
```powershell
$env:PYTHONPATH="backend"
backend\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 18000
```
浏览器访问 `http://127.0.0.1:18000`。

### 4. 运行测试
```powershell
$env:PYTHONPATH="backend"
backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```

---

## 局限性与后续规划（Phase 3B）

- **当前版本（Phase 1 / 2 / 3A / 4 已跑通）的诚实说明**：
  - 当前的 **Real Voice Harmonizer** 采用共振峰保留的相位声码器移调。在主唱自然音域附近的合理跨度（约 `±3–4` 半音）内能较好保留原声质感；但高和声继续往上拉时容易发尖、低和声压得太低时女声容易偏男声——因为纯 DSP 无法模拟真人歌手在**胸声 / 混声 / 头声**之间的自然换声机制。
- **下一步：Phase 3B（个人声音模型训练，如 RVC v2）**：
  1. **个人干声录制**：需要使用者亲自录制约 **5–10 分钟干净干声**，并刻意覆盖自己的**低音区、中音区和高音/头声区**，让模型真正学会本人跨音域的发声习惯。
  2. **本地数据预处理**：在 `Voice Profile` 中补充自动切片、去静音、音域覆盖检查与训练集打包。
  3. **云端 GPU 训练 + 本地推理**：借助云端 GPU 完成约 20–30 分钟训练，将轻量的 `.pth` + `.index` 权重下载回本地磁盘，再通过 `BaseSynthesizer` 接入 `RVCSynthesizer` 实现纯本地推理。

## 声音伦理与歌手授权原则

声音属于歌手个人身份与人格权益。Phase 3B 的个人声音建模**仅限使用本人录音，或已获得歌手本人明确授权的干声素材**；请勿在未经许可的情况下采集、训练或传播他人音色模型，并遵守 Demucs、TorchCREPE、RVC 等上游开源模型的许可协议。
