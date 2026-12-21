# voice/ — vision-box 语音线（移植自 voice-box）

## 来源与改动

移植自 `rule-intelligence-offline-voice-box`（Allwinner T113，`embedded/t113/`），
继承其已实战验证的两件事：**VAD 能量分段参数**与**文本接口即插即用架构**。
核心替换一件：ASR 后端从 sherpa-ncnn conv-emformer int8 换为
**sherpa-onnx streaming zipformer-zh-14M**——手机端实测准确度更高的模型，
Pi 5（4×A76）跑 fp32 14M 实时余量充足，不需要 ncnn int8 的精度牺牲。

| 层 | voice-box 原版 | 本移植 |
|---|---|---|
| 采集 | arecord + VAD 分段 | 同（audioop→numpy，3.13 兼容） |
| ASR | sherpa-ncnn conv-emformer int8，文件级 subprocess | sherpa-onnx zipformer-14M，**流式 Python API** |
| 输出 | jsonl + hook 脚本 | jsonl（冒烟）/ 直连 engine 会话（--engine） |
| 引擎 | home_voice_rules（T113 家居） | vision-box ruleintel 文本会话 |

流式替换文件级的理由：T113 上文件级 subprocess 是算力所迫的妥协，
Pi 5 上流式识别可以边分段边解码，段尾闭合时结果几乎即刻可得——
延迟结构从"段长+识别耗时"变成"段长+尾部解码"。

## 部署（Pi 5）

```sh
sh voice/scripts/setup_pi.sh    # 装 sherpa-onnx + 下载模型（模型权重不在本仓库，许可边界见 LICENSING.md）
python3 -m voice.service        # 冒烟：识别文本 JSONL 输出
python3 -m voice.service --engine   # 接入引擎会话，打印引擎应答
```

usb 麦非默认设备时加 `--device plughw:1,0`（`arecord -l` 查卡号）。
VAD 能量门限默认 500，环境嘈杂用 `--threshold` 调。

## 诚实边界

- 文本接口是插拔点：voice 层不知道视觉存在，视觉命题经由引擎会话
  与语音查询自然会合——"桌面上有没有杯子"的语义问题（观察衰减）
  不属于本层，属 r36 候选议题
- TTS 尚未接入，service.py 里留了 hook 点（`rec["answer"]`）
- zipformer-zh-14M 是通用中文模型；家居命令词场景如需 hotword 强化，
  sherpa-onnx 支持 hotwords 文件参数，后续按需加
- 回声消除未移植（T113 的 playback_muted 逻辑依赖其播放链路），
  等 TTS 落地时一并设计
