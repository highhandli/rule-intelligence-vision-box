# rule-intelligence-vision-box

基于 [rule-intelligence-offline-voice-box](https://github.com/highhandli/rule-intelligence-offline-voice-box) 同一引擎谱系（rule-intelligence devin_r7）的视觉感知实验箱。

摄像头/图片 → 视觉前端（Florence-2 检测）→ 归一化层（计数命题渲染 + 变化节流）→ 规则引擎。
引擎本身零修改：它只吃字符串命题，不关心上游是键盘、麦克风还是摄像头。

## 架构

```
图像帧
  → perception/   Florence-2 目标检测（CPU，封闭词汇前端）
  → normalize/    标签映射 + 计数聚合 + 变化节流（视觉版 VAD）
  → 命题字符串     "画面中人的数量=2个。"
  → engine/       ruleintel r7 副本（单向流入，见 docs/COMPAT.md）
```

关键设计事实（r7 探针实测）：

- 引擎是**量值规则引擎**，不是通用知识库。对象存在性陈述（"有一个杯子"）不在其域内，会被拒答；但**计数命题**（"X的数量=N个"）会被记入会话记忆
- 陈述响应为 `not_applicable` 不是拒绝——是"无事可算"。事实已入记忆，后续疑问句可带出溯源（"绑定第N轮输入"）
- 场景计数无变化时归一化层不发射任何命题（发射节流）
- 计数变化再声明时，引擎的 conflict_update / 变化语义点火——这是本项目的核心观察对象

## 快速开始

```bash
pip install -r requirements.txt
python perception/download_model.py   # 预下载 Florence-2-base（走 hf-mirror）
python demo/run_demo.py               # 用 demo/images 里的示例帧序列跑端到端
python demo/run_demo.py path/to/your/frames  # 自己的图片序列
```

## 硬件目标

- 开发/调试：Windows 10+ x64
- 部署目标：Raspberry Pi 5（Raspberry Pi OS Lite 64-bit）+ 任意 UVC 摄像头
- 视觉推理全部 CPU，无 GPU/NPU 依赖

## 供应链与兼容性

见 `docs/SUPPLY_CHAIN.md`（模型/引擎/依赖的版本与哈希披露）与 `docs/COMPAT.md`（引擎副本的同步纪律）。
