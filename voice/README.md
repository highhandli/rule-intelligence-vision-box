# voice/ — vision-box 语音线（移植自 voice-box）

状态：**端到端已在 Pi 5 实战验证**（2026-12-21）。语音→识别→引擎→规则执行→
状态查询全链路闭合，含两轮架构修正后的最终形态。

## 最终架构（pipeline_vad.py）

```
arecord (plughw USB mic)
  → VadSegmenter          自有能量 VAD，T113 实战参数：3 帧开段 / 7 帧(0.7s)闭段
                          噪声地板启动时自动标定，threshold = floor*2.5 ∈ [300,1500]
  → SherpaStreaming       ctypes 直驱 libsherpa-onnx-c-api.so，常驻识别器，
                          每段独立新流 + 尾部静音 padding + InputFinished 冲刷
  → 文本 → home_voice_rules 引擎（T113 实战引擎原样移植）
  → 设备动作 / 状态查询 JSON
```

模型：**sherpa-onnx streaming zipformer bilingual zh-en**（int8 encoder，
手机端 assets 原物）。enable_endpoint=0——端点检测权完全收归自有 VAD。

## 为什么不是 sherpa-onnx-alsa 一把梭（第一轮架构的尸检报告）

初版用官方 `sherpa-onnx-alsa` 二进制子进程，三处死因：

1. **端点检测在真实声学环境下永不闭合**——两句命令合并成一条无限续长的
   部分结果流，第二句永远丢失。根因：切分权外包给了对噪声地板失明的内部 VAD。
2. **尾帧不冲刷**——轻声音节（"了吗"）在流式尾部被碾压丢失，
   "客厅灯打开了吗"识成"客厅能打开"。
3. **无端点换行**——输出是 `\x1b[2K\r\r0:` 覆盖链，行式读取必然卡死。

修复的核心判断：**"什么时候算说完"是系统级语义决策，不能外包给
通用组件的默认参数**。VAD 持切分权、识别器只管段内转写后，三个病全消：
两句干净分离（各 3.2s），"了吗"完整解码，状态查询闭环。

## ctypes ABI 纪律（血泪）

- 结构体布局逐字节抄 c-api.h，**不得臆造字段**——FeatureConfig 实仅
  2 个 int32（sample_rate/feature_dim），凭"合理想象"补字段直接段错误。
- 符号名随版本漂移：v2.x 是 `SherpaOnnxOnlineStreamAcceptWaveform`
  （不是 SherpaOnnxAcceptWaveform）；`GetOnlineStreamResult` 返回结构体
  指针，简易路径用 `GetOnlineStreamResultAsJson` + 对应 destroy。
  以 `nm -D` 查库 + 头文件为准，不凭记忆写绑定。

## 唤醒词归属：文本层兼容，非声学层死磕（voice-box 遗产验证）

"小律"在声学层持续漂移（丽/绿同音族），热词 score 2.0~4.0 只能扳韵母、
压不住同音字选择。**但这不是阻塞项**：引擎的 19 条误识别别名表在文本层
将变体正规化，`canonical: false` 如实标注。实战证据：识别出"小绿小绿
打开风扇"，引擎照常执行 `home.living_room_fan.turn_on.v1`。
KWS 专用声学通道（sherpa-onnx-keyword-spotter 已在 Pi 就位）留作可选增强，
不是链路依赖。

## 实战验证记录（2026-12-21，Pi 5 @ 192.168.0.4）

```
"小律小律，打开客厅灯"   → 段1 "打开客厅灯"   turn_on  living_room_light
"小律小律，客厅灯打开了吗" → 段2 "客厅灯打开了吗" query_power → power_on=True
                          应答："客厅灯现在是开着的"
```

状态记忆读写路径互证：turn_on 报 already_in_state（此前已开），
查询如实回报 power_on=True——引擎状态不是装的。

## 部署（Pi 5）

```sh
# 运行时：sherpa-onnx v2.0.4 aarch64 静态二进制（pip 无 cp313 wheel）
# 置于 ~/sherpa-onnx/{bin,lib}，模型置于 ~/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20
bash ~/start_voice.sh    # 清僵尸进程 + 启动 pipeline_vad（venv/bin/python）
```

已知坑（都踩过）：`shell=True` 杀父不杀子，僵尸 sherpa-onnx-alsa 占麦
导致后续全部 Device busy——必须 pkill 清洗后再启动；服务存活性验证
先于行为验证（一次 SyntaxError 导致三轮空输出误诊）。

## 跨模态闭环（2026-12-21 下午实战）

语音提问→视觉记忆→血缘应答已闭环，实测数据见 docs/CROSSMODAL_TEST.md：
"房间里有什么" → 枚举扇出合成（封闭词表合法枚举，数字全部引擎血缘）；
"椅子有几个" → 单实体直通"椅子为1个（绑定第3轮输入）"。
路由：场景查询模式（有什么/多少/几个/哪里）先于设备引擎——
否则"房间"会被设备引擎误配 bedroom_light。

## 低电平失聪与 AGC（第二轮架构修正）

USB 麦语音峰值 RMS ~500，zipformer 训练分布期望几千——低电平输入
**干净地返回空串**（不报错、不部分正确）。控制变量实验证明增益是唯一
生效变量（padding 无关）。修复：段级 AGC 峰值归一化到 2500、上限 8x，
VAD 门限下限 300→80。教训入账：**"识别为空"也是一种需要控制变量
隔离的病灶，不能默认归因于发音或模型**。

## 水表语音闭环与 piper TTS（2026-12-24）

`pipeline_vad.py` 现在有一个独立的表计查询路由：
"水表读数多少"类文本不进入普通场景记忆查询，而是通过
`MeterRequestChannel` 要求 camera daemon **当场重新拍摄**。返回文本由
piper 播报；播报期间设置短暂的 echo suppression 窗口，避免系统把自己的
答案再次当语音输入。

TTS 适配器为 `voice/tts_piper.py`：piper 合成 → `aplay` 输出。已部署
`zh_CN-huayan-medium` 与 `en_US-lessac-medium`，`PIPE_TTS_LANG=auto`
时纯英文走英文 voice，中文或中文夹少量字母（CPU、选项 E）默认走中文
voice。音频设备在部署脚本中应按 USB VID:PID 解析，不能依赖
`CARD=Device_1` 这类会随枚举漂移的名字。

实战结果：连续两次回答 **249.5 m³** 并成功播报；后续低光照帧诚实拒答
"看不清/无法确认"。拒答是零伪造纪律的一部分，不是语音链路失败。

当前安装校准版启动脚本：`voice/scripts/start_live_meter.sh`。脚本按 USB
VID:PID 解析麦克风/喇叭、按 `/dev/v4l/by-id/...` 解析摄像头，并启用
ORB 定位 + wheelnet + 5 帧中值采集。`meter_face_ref.png` 是现场安装
artifact，不随仓库 redistribution。

## 开口项

- 唤醒词在声学层整段丢失时，裸命令也会执行——门禁语义（"没说小律不许动"）
  是否需要，待产品决策
- 设备 action 目前是模拟 hook（state_verification.hook_mode=simulated），
  接 GPIO/继电器才算真开灯
- echo suppression 目前是时间窗，不是真正的声学回声消除；远场噪声下仍可能
  截获播报尾音
- 水表下方小数指针盘尚未独立读取，当前小数位来自主字轮相位估计
- 观察命题进会话后，"桌面上有没有杯子"的 freshness 语义——r36 候选议题，
  见 docs/ROADMAP.md 第 3 节
