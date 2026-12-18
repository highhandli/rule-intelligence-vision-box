# Raspberry Pi 5 部署指南

## 系统

Raspberry Pi OS Lite 64-bit（Bookworm）。用 Raspberry Pi Imager 烧录时预设：
- 启用 SSH（密码或密钥）
- WiFi 凭证
- 主机名建议 `vision-box`

不要装桌面版：无头运行，内存留给模型。

## 基础环境

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y python3-venv python3-pip v4l-utils git
python3 -m venv ~/venvvision
source ~/venvvision/bin/activate
```

## 依赖安装（ARM64 注意）

Pi 上 torch 用官方 PyPI wheel 即可（aarch64 manylinux，CPU-only 默认）：

```bash
pip install torch torchvision
pip install transformers timm einops pillow opencv-python-headless huggingface_hub
```

aarch64 的 opencv 若编译卡死，改用 `sudo apt install python3-opencv` 并在 venv 里 `--system-site-packages`。

## 模型下载

```bash
HF_ENDPOINT=https://hf-mirror.com python perception/download_model.py
```

国内网络务必走 hf-mirror。模型约 0.5GB（base），放 `~/.cache/huggingface`。

## UVC 摄像头

插入后验证：

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-ctrls    # 查曝光/增益控制范围
```

**锁定曝光**（变化检测的帧间一致性前提）：

```bash
v4l2-ctl -d /dev/video0 --set-ctrl auto_exposure=1
v4l2-ctl -d /dev/video0 --set-ctrl exposure_time_absolute=200
v4l2-ctl -d /dev/video0 --set-ctrl white_balance_automatic=0
```

数值因摄像头而异，以 `--list-ctrls` 的范围为准。锁完对着固定场景连拍两张比对——像素级几乎无差异才算锁好。

## 运行

```bash
python demo/run_demo.py                 # 静态图片序列验证
# 实况模式（phase 3）另行说明
```

## 性能预期（Pi 5, CPU-only）

Florence-2-base 单张检测估计 5-20 秒（A76×4）。这不是缺陷——发射节流本来就意味着引擎只消费"变化"，秒级延迟对场景监控语义可接受。
