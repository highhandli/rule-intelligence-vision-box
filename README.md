# Vision Box / 视觉盒子

> **Downstream embedded distribution / 下游嵌入式衍生仓库**
>
> This repository is a vision-perception experiment box based on
> `highhandli/rule-intelligence`, implementation `implementations/devin_r7`.
>
> 本仓库是面向 Raspberry Pi 5 的**视觉感知实验箱**，衍生自
> `highhandli/rule-intelligence` 的 `implementations/devin_r7`。
> 目标是在无云、无大模型推理依赖（视觉前端除外）、低功耗的本地硬件上完成
> 图像检测、计数命题生成、规则推理与带血缘的问答。
>
> **Upstream / 上游仓库**:
> `https://github.com/highhandli/rule-intelligence`
>
> **Upstream base commit / 上游基准提交**:
> `debd07616ce20d37629a96641b388b72a235b4a1`（2026-12-18）
>
> 引擎内容已验证与该快照逐字节一致（仅行尾符归一化为 LF，见
> `docs/COMPAT.md`）。后续同步上游时必须以这个 commit 作为记账基准。

## Licensing / 许可

AGPL-3.0（见 `LICENSE`），许可范围界定见 `LICENSING.md`。
外部组件（Florence-2 / PyTorch / transformers 等）保留各自上游许可证，
本仓库不分发模型权重。

## 架构

```
图像帧
  → perception/   Florence-2 目标检测（CPU，封闭词汇前端）
  → normalize/    标签映射 + 计数聚合 + 变化节流（视觉版 VAD）
  → 命题字符串     "画面中人的数量=2个。"
  → engine/       ruleintel r7 副本（单向流入，见 docs/COMPAT.md）
```

关键设计事实（r7 探针实测）：

- 引擎是**量值规则引擎**，不是通用知识库。对象存在性陈述（"有一个杯子"）不在其域内，
  会被拒答；但**计数命题**（"X的数量=N个"）会被记入会话记忆
- 陈述响应为 `not_applicable` 不是拒绝——是"无事可算"。事实已入记忆，
  后续疑问句可带出溯源（"绑定第N轮输入"）
- 场景计数无变化时归一化层不发射任何命题（发射节流）
- 计数变化再声明时，引擎的 conflict_update / 变化语义点火——这是本项目的核心观察对象

## 快速开始

```bash
pip install -r requirements.txt
python perception/download_model.py   # 预下载 Florence-2-base（走 hf-mirror）
python demo/run_demo.py               # 用 demo/images 里的示例帧序列跑端到端
python demo/run_demo.py path/to/your/frames  # 自己的图片序列
```

感知层实测数据（7 张图的真实场景野外测试，含性能、失效模式、normalize 层设计需求）：
`docs/PERCEPTION_FIELD_TEST.md`

## 硬件目标

- 开发/调试：Windows 10+ x64
- 部署目标：Raspberry Pi 5（Raspberry Pi OS Lite 64-bit）
- 视觉推理全部 CPU，无 GPU/NPU 依赖
- 实测成本（Pi 5）：单帧 OD+caption 约 28-76s，随检出数伸缩；
  适配分钟级抽帧的延时素材路线，不适配实时监控

## 语音线（voice/，2026-12-21 实战验证）

语音输入链路已移植并端到端验证：**麦克风 → 自有 VAD 分段 → ctypes 常驻
zipformer 识别 → T113 家居规则引擎 → 设备动作/状态查询**。
“客厅灯打开了吗”由记忆状态如实应答。架构要点与三轮调试尸检见
voice/README.md——核心教训：话语切分权不能外包给通用组件的默认参数。

## 供应链与兼容性

见 `docs/SUPPLY_CHAIN.md`（模型/引擎/依赖的版本与哈希披露）与
`docs/COMPAT.md`（引擎副本的同步纪律）。

## 同谱系仓库

- 上游：`highhandli/rule-intelligence`（书 + 两个独立实现）
- 姊妹下游：`highhandli/rule-intelligence-offline-voice-box`（T113 离线语音盒子）
