# 第三方声明与二次开发说明

本仓库（`Image-quality-advancing`）中的原创代码、推理管线、后训练权重 `models/anime_face_x4.pth`、打包配置、应用图标与文档均以 **MIT + NO CLAUDE License (MITNC-1.0)** 发布，完整条文见 [LICENSE](LICENSE)。

本项目包含并基于下列第三方开源项目与资源，各第三方组件保留其原有版权与许可协议。

## 图形界面上游

- 项目 `fengmic/AnimeUpScale`（提交 `17c7dcacbb6e2f7eb6ee851761495bc1f15d0b56`）
- 许可 MIT License，版权归 fengnian 所有，完整许可文本保存在 [packaging/licenses/LICENSE-AnimeUpScale.txt](packaging/licenses/LICENSE-AnimeUpScale.txt)
- 上游地址 <https://github.com/fengmic/AnimeUpScale/tree/17c7dcacbb6e2f7eb6ee851761495bc1f15d0b56>

## 模型底模与推理框架

- `RealESRGAN_x4plus_anime_6B`（`xinntao/Real-ESRGAN`），采用 BSD 3-Clause License，仓库内权重在此底模上完成了针对二次元人脸与背景的多阶段后训练。<https://github.com/xinntao/Real-ESRGAN>
- `spandrel`，采用 MIT License。<https://github.com/chaiNNer-org/spandrel>
- `PyTorch`，采用 BSD 3-Clause License。<https://pytorch.org/>

## 运行时、图标与字体

- `Qt`、`PySide6` 与 `Shiboken` 6.8.3，动态加载使用，遵循 LGPL-3.0-only / GPL-3.0-only，许可文本见 [packaging/licenses/LGPL-3.0-only.txt](packaging/licenses/LGPL-3.0-only.txt) 与 [packaging/licenses/GPL-3.0-only.txt](packaging/licenses/GPL-3.0-only.txt)。<https://download.qt.io/archive/qt/6.8/6.8.3/submodules/>
- `Lucide` 界面操作图标，采用 ISC License，许可文本见 [packaging/licenses/LICENSE-Lucide.txt](packaging/licenses/LICENSE-Lucide.txt)。<https://lucide.dev/>
- 思源宋体（Source Han Serif SC，SIL OFL 1.1）与 Anthropic Serif 合并字体包，来自 `Yanqiu-01/suti-code`，思源宋体许可文本见 [packaging/licenses/OFL-1.1-SourceHanSerif.txt](packaging/licenses/OFL-1.1-SourceHanSerif.txt)。<https://github.com/Yanqiu-01/suti-code>
