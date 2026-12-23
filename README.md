# Image-quality-advancing (Anime Face Upscaler)

<p align="center">
  <img src="src/animeupscale/assets/app_icon.png" alt="Anime Face Upscaler Icon" width="120" />
</p>

面向二次元插画与人物画面的 4 倍超分辨率桌面工具与命令行推理程序，内置在 `RealESRGAN_x4plus_anime_6B` 基础上针对人脸细节与背景纹理联合后训练得到的权重 `models/anime_face_x4.pth`。

## 主要功能

- 支持把单张或多张图片、整个文件夹直接拖入窗口或程序图标，批量队列逐张放大 4 倍。
- 结果默认保存回原图所在目录（如 `春日.jpg` 输出 `春日_x4.png`），遇到重名自动递增编号，也可在界面中单独指定保存位置。
- 内置原图、滑动对比、放大图三种预览模式，支持取消后继续处理未完成项。
- 推理引擎采用低显存分块机制（默认 `tile_size=384`、`overlap=64`），在 CUDA 上自动启用 `float16` 与 `channels_last`，单批完成后自动将模型卸载回内存以释放显存，无 GPU 时自动回退到 CPU `float32`。
- 提供命令行模式，方便脚本批处理与自动化集成。

## 模型与实测指标

内置权重 [models/anime_face_x4.pth](models/anime_face_x4.pth)（35,894,566 字节，SHA256 `3168a656505ef12070ec5de29bbc47823cc2b25c5a9673276e1558e5415c22fc`）基于 `RealESRGAN_x4plus_anime_6B`（6-block RRDBNet）完成了 1500 步人脸适配、600 步 LPIPS 0.08 续训，以及 600 步人脸与背景配对微调（152 张训练源图、35 张验证源图、760 组训练对）。

在包含 bicubic、轻度退化与强退化共 144 组样本的测试集上，微调前后对比如下。

| 指标 | 微调前基线 | 当前权重 |
| --- | --- | --- |
| 全图平均 PSNR (dB) | 34.38 | 34.62 |
| 全图平均 SSIM | 0.8847 | 0.8880 |
| 全图平均 LPIPS (Alex) | 0.2485 | 0.2467 |
| 人脸区域 PSNR (dB) | 35.07 | 35.32 |
| 人脸区域 SSIM | 0.8865 | 0.8904 |
| 背景区域 PSNR (dB) | 34.40 | 34.63 |
| 背景区域 SSIM | 0.8840 | 0.8870 |

在 RTX 2080 SUPER 上使用默认 `tile_size=384`、`overlap=64` 和 `float16` 推理单张 512×512 图像耗时约 0.23 秒（FP32 为 0.38 秒）。

## 安装与运行

建议使用 Python 3.10 至 3.12。若需 GPU 加速，请先按本机 CUDA 版本安装对应的 PyTorch 轮子，再安装其余依赖。

```bash
pip install -r requirements.txt
pip install -e .
```

### 启动图形界面

```bash
python -m animeupscale
```

也可以在启动时直接传入图片或目录路径，窗口打开后会自动加入待处理队列。

```bash
python -m animeupscale path/to/image.png
```

### 命令行推理

通过应用入口以 `--cli` 模式调用，或直接运行 `src/infer_anime_sr.py`。

```bash
python -m animeupscale --cli input.jpg output.png
python src/infer_anime_sr.py models/anime_face_x4.pth input.jpg output.png --tile-size 384 --overlap 64 --precision auto
```

常用命令行参数说明如下。

- `--tile-size` 分块尺寸，须为 16 的正整数倍，默认 `384`。
- `--overlap` 分块重叠像素，须为小于 `tile-size` 的 16 的非负整数倍，默认 `64`。
- `--precision` 推理精度，可选 `auto`、`float16`、`float32`，默认 `auto`（CUDA 用 FP16，CPU 用 FP32）。
- `--cuda-memory-fraction` 单进程 CUDA 显存上限比例，默认 `0.4`。
- `--self-ensemble` 开启 8 方向旋转翻转集成，提升细节稳定性同时增加推理耗时。

## Windows 独立程序打包

仓库内提供了 PyInstaller 打包配置 [packaging/animeupscale.spec](packaging/animeupscale.spec)。在包含 `PySide6`、`torch`、`spandrel` 与 `PyInstaller` 的环境中执行下列命令即可生成绿色版目录。

```bash
pip install pyinstaller
pyinstaller --noconfirm --clean packaging/animeupscale.spec
```

产物位于 `dist/AnimeFaceUpscaler/`，包含 `AnimeFaceUpscaler.exe`、`anime_face_x4.pth`、`使用说明.txt` 与 `_internal/` 运行时目录。移动程序时请保持整个目录完整。

## 目录结构

```text
.
├── models/
│   └── anime_face_x4.pth          # 4× 二次元人脸与背景超分权重
├── packaging/
│   ├── animeupscale.spec          # PyInstaller 打包配置
│   ├── 使用说明.txt               # 桌面版使用说明
│   └── licenses/                  # 第三方组件许可文本
├── src/
│   ├── infer_anime_sr.py          # 低显存分块推理核心与 CLI
│   └── animeupscale/              # PySide6 图形界面、图标、字体与运行钩子
├── LICENSE                        # MITNC-1.0 许可协议
├── NOTICE.md                      # 第三方声明与上游归属
├── pyproject.toml
└── requirements.txt
```

## 许可协议

本项目采用 **MIT + NO CLAUDE License (MITNC-1.0)** 许可协议发布，完整条文见 [LICENSE](LICENSE)。第三方开源组件与上游项目的版权声明见 [NOTICE.md](NOTICE.md)。
