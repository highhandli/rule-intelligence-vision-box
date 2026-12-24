# SUPPLY_CHAIN.md — 供应链披露清单

本项目的所有外部物料登记于此。规则：版本号不够，**哈希/签名才是锚点**。

## 模型

| 物料 | 版本 | 锚点 | 来源 |
|---|---|---|---|
| Florence-2-base | microsoft/Florence-2-base（HF） | 下载后登记 snapshot commit hash（见下） | huggingface / hf-mirror 镜像 |
| wheel_net_meter.pt | installation-calibrated prototype, 2026-12-24 | sha256 `c527a9e455cc94266dd69de389f6a222161687894575a07928ee644ac6c2fc22` | 本仓库 `models/`；仅适用于当前水表安装校准，不是通用模型 |
| zh_CN-huayan-medium | piper voice | 部署 artifact，哈希待补登 | rhasspy/piper voices |
| en_US-lessac-medium | piper voice | 部署 artifact，官方 sha256 已在部署时校验；仓库内未存权重 | rhasspy/piper voices / hf-mirror |

下载完成后在此登记：
```
snapshot commit: 5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac
下载日期: 2026-12-18
镜像路径: hf-mirror.com（HF 直连超时环境下的镜像）
本地缓存: ~/.cache/huggingface/hub/models--microsoft--Florence-2-base
权重文件 sha256:（部署锁定时补登 model.safetensors 哈希）
```

## 引擎

见 docs/COMPAT.md —— devin_r7 副本，manifest sha256
`d94cbf5442455acf262870296be81c9e6c16fd9b6be950f14871535de2d1b900`。

## Python 依赖

开发机（Win10, Python 3.12 venv）验证基线 2026-12-18：

```
torch==2.5.1+cpu          # 注意：torch 2.16+py3.13 在 Win10 1909 上 DLL 加载失败；
torchvision==0.20.1+cpu   # 3.12+2.5.1 是实证可用组合。Pi 上无此约束
transformers==4.48.3      # Florence-2 trust_remote_code 兼容版本，勿轻易升级
timm==1.0.32
einops==0.8.2
pillow==13.0.0
opencv-python-headless==5.1.0.95
huggingface_hub==0.36.2
rapidocr==（2026-12-24 新增，锁定待补）
onnxruntime==（2026-12-24 新增，锁定待补）
```

Pi 部署锁定时补登 aarch64 侧的 `pip freeze` 全量输出 + 各 wheel sha256。

## 演示图片

`demo/images/` 来自 COCO val2017 公开数据集（images.cocodataset.org），
仅作管道验证用，不构成任何训练/微调输入。
