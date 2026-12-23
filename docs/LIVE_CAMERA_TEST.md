# 真机摄像头+语音实战档案（2026-12-23，Pi 5 @ 192.168.0.4）

视觉线首次对**真 UVC 摄像头和活房间**部署，闭环打通：摄像头帧→Florence-2
→计数命题→r7 会话引擎→语音提问带血缘应答。本线是文件回放向实战运行的毕业礼。
英文版见 `LIVE_CAMERA_TEST_en.md`。

## 硬件

- UVC 摄像头 1280x720 MJPG（`/dev/video0`，自带麦克风 card 2，未启用）
- 新独立 USB 麦克风（card 3，`USB PnP Sound Device`，`plughw:3,0`）
- Raspberry Pi 5，4GB

## 麦克风投运排障记录

1. **采集音量默认是零。** `amixer -c 3` 显示 `Mic Capture Volume = 0/16`——
   录到的全是放大后的静音。修复：`amixer -c 3 cset numid=3 12`。这是值得写进
   任何部署指南的投运陷阱：设备工作正常、电平表有信号，但录到的流几乎是空的。
2. **硬件 AGC 关闭。** 该卡有 `Auto Gain Control` 开关（默认开）。启动脚本中
   已关闭；无论开关噪声地板都在 ~100 左右，AGC 并非地板成因——但开着它
   有静音期噪声泵升风险，保持关闭。
3. 增益 12 下噪声地板 ~100 RMS（旧麦 ~10）——廉价麦自噪声更高。
   VAD 门限自动标定到 ~250。

## 摄像头守护进程架构（`voice/camera_daemon.py`）

- 守护线程内嵌于 `pipeline_vad`，与语音查询路径共享同一个 `SceneBridge`
  和 r7 引擎实例；全部桥访问经锁串行化。
- 循环：抓帧→Florence-2 OD→normalize/counts→`bridge.ingest_counts`
  →休眠 `PIPE_CAMERA_INTERVAL`（默认 90s）。
- Florence 在摄像头线程懒加载：**语音第一秒即在线**，视觉约 5s 后加入——
  正确的降级顺序。
- **冻结帧复活**：拔插摄像头后 v4l2 句柄永远返回*最后缓冲帧且 `ok=True`*——
  通过跨周期字节相同帧检测（现场两帧 md5 一致实锤）。疗法：每帧指纹化，
  完全重复即重建设备。此故障不做哈希比对则不可见——肉眼无法区分静态场景
  与死亡画面。

## 检测质量发现

| 因素 | 效果 |
|---|---|
| 采集分辨率 640x480→1280x720 | 单帧检出 1→3（吊扇、门、家具）；即使 Florence 内部会缩放，小物体仍需足够像素 |
| 平台 torch 差异 | 同帧同检测器：Pi（torch 2.16.0）ndet=1 vs PC（torch 2.5.1）ndet=3（`door`、`door handle`、`mechanical fan`）——Pi 侧 torch 检出**更稀疏**，与 zebra 时代观察一致（frame1 57 vs 46）。跨平台审计回放必须钉版本 |
| 机位摆放 | 首次摆位（贴地、前景遮挡）如实检出 `furniture,table`——检测器是对的，场景本身没内容。抬高无遮挡摆位、亮度~113 才能出真实体 |

## 语音稳定性：稳态滤波器

一小时无人值守观测（空房间）：**40 分钟 66 次误触发**，全部正确解码为空
（无幻觉——零排放纪律成立），但每次白烧 0.4-2.2s ASR CPU。经 AGC 增益
反推验尸：

- 噪声事件峰值 RMS ~420-620，语音 ~650-830——**电平重叠，音量分不开**
- 但形状分得开：持续房间噪声 `peak/mean ≈ 1.26`，语音爆发 `peak/mean ≈ 2.7-4`

修复：`peak/mean < 1.6 且 dur > 1.0s` 时跳过解码——每次跳过落审计日志。
实战结果：6 秒持续噪声怪（ratio 1.33/1.56）被精准拦截，用户语音不受影响。
三个整 6.0 秒分段是铁证：6.0s 是分段上限，说明噪声从未低于门限——
持续源而非瞬态。

## 资源占用（真摄像头+视觉+语音，1 小时）

| 指标 | 数值 |
|---|---|
| 管线预热后 RSS | **1.95GB**，整小时平坦——零漂移 |
| 系统内存 | 2.0-2.1GB / 4GB |
| loadavg | 0.2-0.9 |
| 推理节奏 | 每 90s 一帧 14-17s（视觉占空比 ~18%） |
| 视觉竞争下 ASR 延迟 | 0.45-2.4s/段（无竞争时 0.39s） |

对照文件回放时代：live 管线是同一内存级别——摄像头本身无可测开销，
成本全在 Florence 推理，90s 节奏摊薄。

## 实战验证实录

```
语音："房间里有什么"（2.8s 段，干净切分）
  → "画面中有：ceilingfan1个、门扇1个（第1帧观察）"

frame24（无人值守一小时后用户重回房间）：
  furniture, human face, mechanical fan, person
  → 记忆从空房间翻转为 人物=1——在场检测活体上线
```

## 已知缺陷（如实清单）

- ASR 音近误字："风扇有几个"识别成"风扇摇几个"（yǒu→yáo），计数查询
  模式匹配断裂——引擎如实拒答。无架构级疗法；热词强化只能缓解。
- Pi 侧稀疏检出（上述平台差）：当前房间光照下每帧 3 个实体是上限。
- 英文原 token（`ceilingfan`、`furniture`、`humanface`）出现在应答中——
  LABEL_ZH 词表欠债，难看但诚实。
- 变形计数查询的 `engine_passthrough` 把引擎原始拒答文本原样倒出——
  最终需要更友好的渲染层。

## 部署咒语

```bash
# ~/start_live.sh
amixer -c 3 cset numid=3 12            # 采集音量（默认是零！）
amixer -c 3 sset 'Auto Gain Control' off
export PIPE_MIC=plughw:3,0 PIPE_CAMERA=1
export PIPE_CAMERA_INTERVAL=90 PIPE_CAMERA_WIDTH=1280 PIPE_CAMERA_HEIGHT=720
nohup venv/bin/python voice/pipeline_vad.py >/tmp/pipe_stdout.log 2>&1 &
```
