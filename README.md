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

## 真机实战部署（live camera，2026-12-23）

视觉线已从文件回放毕业到**活房间实况**：UVC 摄像头每 90 秒抓帧 → Florence-2
→ 计数命题持续入引擎记忆，语音提问实时应答。

```
"房间里有什么" → "画面中有：ceilingfan1个、门扇1个（第7帧观察）"
```

Live deployment highlights / 真机要点：

- **camera daemon**（`voice/camera_daemon.py`）：守护线程内嵌语音管线，
  与语音查询共享同一引擎实例（锁串行）；Florence 懒加载——语音第一秒在线，
  视觉随后加入（正确的降级顺序）
- **frozen-frame resurrection / 冻结帧复活**：拔插摄像头后 v4l2 句柄永远
  返回最后缓冲帧且 ok=True——哈希指纹检测+自动重开设备
- **稳态噪声滤波**：空房间 40 分钟 66 次误触发的验尸发现——噪声与语音
  电平重叠但形状可分（peak/mean 1.26 vs 2.7-4），稳态段解码前跳过，
  每次跳过落审计日志
- **资源实测（1 小时无人值守）**：语音+视觉常驻 **1.95GB RSS 零漂移**，
  系统 2.0-2.1GB/4GB；单帧推理 14-17s，ASR 0.45-2.4s/段
- **在场检测**：用户重回房间被 frame24 捕获——记忆从空房间翻转为
  人物=1，活体感知证据
- 跨平台检测差确认：同帧 Pi（torch 2.16）ndet=1 vs PC（torch 2.5.1）ndet=3，
  审计回放必须钉平台版本

完整档案：`docs/LIVE_CAMERA_TEST.md`（中文）/ `docs/LIVE_CAMERA_TEST_en.md`。
部署咒语见档案末节（含 USB 麦采集音量默认为零的投运陷阱修复）。

### 表计读数：从整行 OCR 到齿轮字轮闭环（2026-12-24）

水表 v1 读数经用户真值更正为 **249 m³** 整数（初报 24.9 系滚轮窗口物理
分隔点被误作小数点）。教训入账：**结构闸挡得住读不出，挡不住读错——
没有真值对照的验证是伪验证**。

2026-12-24 现场闭环升级为 v2：语音查询触发摄像头**当场重新拍 5 帧**
（中值降噪）→ ORB/单应矩阵从参考表盘定位字轮窗口 → 透视校正 →
installation-calibrated gear-wheel CNN 分别识别 5 个连续滚动字轮的
数字与相位 → 证据不足时拒绝播报。用户现场确认真值约 **249.5 m³**；
Pi 5 语音链路已连续两次完整播报“水表读数约为二百四十九点五立方米”。

边界必须明说：当前 wheelnet 是**单表安装校准原型**，不是通用水表模型；
小数位目前由主字轮相位估计，下方小数指针盘尚未独立读取。低光照或
定位证据不足时正确行为是拒答，而不是硬报数字。见 `docs/ROADMAP.md` 第 1 节。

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
