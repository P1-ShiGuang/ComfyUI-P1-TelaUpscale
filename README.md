# ComfyUI-P1-TelaUpscale

P1_时光 自研节点：**`P1_Tela超分(TaoMate 2K·滑窗+首帧)`**（`P1_TelaTaoMateUpscale`）

用 **tela**（C++/CUDA 推理引擎）跑 **TaoMate-RefVSR** 参考引导 2K 视频超分（480p → 2592×1440）。
**一个节点**替代官方整条采样链（条件编码 + 采样 + 解码）；自带**时间滑窗**（>5s 长片）与**高清首帧**；
模型全部走 ComfyUI 自己的 `models/` 目录（默认 auto 自动挑标准文件，也可逐个下拉指定）。

节点路径：`P1_时光 / P1_Tela超分(TaoMate 2K·滑窗+首帧)`

---

## 特性

- **参考图动态槽** `reference_images`（`io.Autogrow`，`reference_1..9`）：**接几张显示几张**，自动多留一个空槽，最多 9 张；`<Picture N>` 编号按槽位顺序（空槽跳过）。
- **模型自动查找**：checkpoint / text_encoder / video_vae / video_vae_decode / audio_vae / upsampler / lora 全部走 ComfyUI `models/` 下拉；默认 `auto` 按规则自动挑标准文件，也可选具体文件。
- **时间滑窗**：`window_frames=141 / window_overlap=39` —— 5s 片自动单窗（结果不变），15s 自动排 4 窗融合，显存恒定；更长也能跑。
- **高清首帧** `first_frame`（可选，透传 `--first-frame`）：放与视频开头对应的高清开场帧；**不算 `<Picture N>`、不要写进提示词**。
- **显存**：`vram_budget` 填**你的显卡显存总大小**（`auto` 自动读显卡 / `24gb` / `20gb` / `16gb` / `12gb` / `10gb` / `8gb` / `6gb`），或 `vram_custom_gb` 自己填数字（如 `13`）；节点**统一减 3GB** 后传给 tela（`--vram-budget`）：20GB 卡→`17gb`、16GB→`13gb`、12GB→`9gb`、10GB→`7gb`、8GB→`5gb`、6GB→`3gb`（留 3GB 给系统/桌面/ComfyUI）。
- **自动找 tela.exe**：`tela_exe` 参数 → 环境变量 `TELA_EXE` → `PATH` → `%LOCALAPPDATA%\tela\bin\tela.exe` → `custom_nodes/*/.runtime/tela-*/bin/tela.exe`。
- 取消队列会 kill 掉 tela 子进程；运行前会先腾 ComfyUI 的显存（tela 自己峰值 ~17/20 GiB）。

---

## 安装

### 1) 装插件

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/P1-ShiGuang/ComfyUI-P1-TelaUpscale.git
```

重启 ComfyUI。无额外 pip 依赖（ComfyUI 自带 torch / numpy / PIL）。
要求较新的 ComfyUI（`comfy_api.latest` V3 schema + `io.Autogrow`；0.49.x 实测）。

### 2) 装 tela 引擎（Windows）

- **官方脚本（联网）**：PowerShell 执行
  ```powershell
  irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex
  ```
  自动按显卡选 CUDA 版本，装到 `C:\Users\<你>\AppData\Local\tela`。
- **离线运行时**：把 `tela` 文件夹（含 `bin\tela.exe` 及 dll，约 750 MB）复制到 `%LOCALAPPDATA%\tela`
- **自检**（cmd）：
  ```bat
  "%LOCALAPPDATA%\tela\bin\tela.exe" --version
  ```
  应输出 `sfumato tela 0.5.26 (abi v5)`（版本号随更新变化）。

### 3) 模型（放到 `ComfyUI/models/`）

| 文件（含子目录名照放） | 大小 | 目录 | 说明 |
|---|---|---|---|
| `MiniMax-H3/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 20.97 GB | `diffusion_models/` | DiT（Ref2VA pruned int8） |
| `MiniMax-H3/qwen3vl_32b_minimax_h3_int4.safetensors` | 14.73 GB | `text_encoders/` | 文本编码器（w4a8） |
| `MiniMax-H3/minimax_h3_video_vae_fp16.safetensors` | 5.21 GB | `vae/` | 视频 VAE（编码） |
| `MiniMax-H3/minimax_h3_video_vae_int8_convrot.safetensors` | 2.81 GB | `vae/` | 视频 VAE（解码） |
| `MiniMax-H3/minimax_h3_audio_vae_fp32.safetensors` | 0.61 GB | `vae/` | 音频 VAE |
| `TaoMate-RefVSR-upsampler.safetensors` | 1.38 GB | `latent_upscale_models/` | TaoMate upsampler |
| `TaoMate-RefVSR/adapter.safetensors` | 2.48 GB | `loras/` | TaoMate adapter（可选，可设 `none`） |

来源：`Comfy-Org/MiniMax-H3`（HF）、`TaoLiveAIGC/TaoMate-RefVSR`（adapter）、`Denoche/ComfyUI-TaoMate-RefVSR`（社区共享 upsampler）、`sfumato-ai/MiniMax-H3-INT4`（int4 文本编码器）。
缺模型时节点会在起 tela 之前抛出中文提示（告诉你缺哪个、放哪个目录）；也可直接 `tela pull ref2va --quant text=w4a8` 拉取。

### 显存/内存/速度参考（实测 RTX 3080 20G / 64G RAM / 24fps，480p → 2592×1440）

| 片长 | 帧数 | 窗口 | 预算 16gb 耗时 | 峰值 |
|---|---|---|---|---|
| 5 s | 124 | 单窗 | 5.2–6 min | 16.5–16.9 GiB |
| 15 s | 362 | 4 窗 | 21–24 min | 16.8–17.0 GiB |
| 同上，预算 8gb | 362 | 4 窗 | 只慢 3–4% | 9.52 GiB（成片与 16gb 逐像素一致） |
| 旧版 `auto`（不设预算顶格） | 124 | 单窗 | 不更快 | 19.10 GiB（这就是为什么现在 auto=自动减 3GB） |

---

## 节点参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `video` | — | `LoadVideo` 的源视频（480p / 24fps 最佳） |
| `reference_images` | 动态 | 参考图动态槽 `reference_1..9`（可只接 1 张起；接几张 `<Picture N>` 编到几） |
| `prompt` | 空 | 六段式提示词（见下「提示词写法」） |
| `checkpoint` … `lora` | `auto` | 6 个必需模型 + lora；auto 按规则挑；下拉可指定 |
| `lora_strength` | 1.0 | adapter 强度 |
| `scale` | 3.0 | 480p→2K 用 3（720p→2K 用 2） |
| `denoise` / `steps` / `seed` | 0.5 / 2 / 42 | 官方默认值，保持即可 |
| `spark` | `on` | Spark 稀疏注意力（on/off） |
| `vram_budget` | `auto` | **你的显卡显存总大小**：`auto`=自动检测 / `24gb` / `20gb` / `16gb` / `12gb` / `10gb` / `8gb` / `6gb`。节点统一减 3GB 传给 tela（16GB 卡→`--vram-budget 13gb`） |
| `vram_custom_gb` | `0` | 自定义显卡显存 GB（如 `13`、`12.5`）；`>0` 时优先于上面的下拉/auto，同样减 3GB。不用留 0 |
| `window_frames` | 141 | 时间窗帧数（合法 17k+5：56/73/90/107/124/141/158/175/…；0=单窗） |
| `window_overlap` | 39 | 窗口重叠（< window_frames；常用 22/39/56） |
| `window_blend` / `window_rope` | `warmup` / `local` | 窗口融合 / RoPE 方式 |
| `quant_dit` / `quant_text` / `quant_vae_dec` | `auto` | 量化，按文件名自动推断；一般不用改 |
| `extra_options` | 空 | 原样透传 tela 命令行参数，一行一个（如 `--crf 14`） |
| `first_frame` | 可选 | 高清首帧（`--first-frame`）；**只在和视频开头匹配时用**；不编号、提示词别写它 |
| `tela_exe` | 空 | 留空=自动找；也可填 tela.exe/TELA.EXE 完整路径 |

**合法帧数**（24fps，`17k+5`）：5s=124、10s=243、15s=362、20s=481、30s=719…

---

## 提示词写法（按原作者 & 官方规范）

**原作者 TaoMate-RefVSR README · Usage Recommendations：**
1. **Describe the actual video content** — 主体、服装/物件、材质纹理、场景、光照、运动、要恢复的细节；描述要与输入视频和参考图一致。
2. **Choose clear, relevant references** — 同一人物/物件的高清图，脸/服装/纹理清楚；避免糊、重压缩、过曝的图。
3. **Explain each reference's role** — 在提示词里点名 `<Picture 1>`、`<Picture 2>`…（顺序 = `--ref` 顺序），写明每张图引导什么外观/纹理。
4. **HD opening frame 只在和视频开头匹配时用**（`--first-frame`）；其它外观/细节参考走 `--ref`。

**官方六段式（MiniMax-H3 Ref2VA）**：`subject_definitions:` → `summary:` → `retention_analysis:` → `detailed_description:` → `overall_soundscape:` → `non_diegetic_music:`。
`detailed_description` 以 `[Shot 1]` 开头（无时间戳），多用官方收尾句：
`Keep the original lighting, colours and background consistent across frames.` /
`Produce natural, temporally consistent detail without exaggerated sharpening or skin smoothing.`

**硬规则**：
- 只写源片里真实有的内容（这是参考引导修复，不是文生视频，别编剧情）；
- `<Picture N>` = 实际接通的参考图顺序；空槽/被忽略的跳过；`first_frame` 不编号、不要提；
- 每张参考图都要点名作用（外观 / 材质 / 只当环境板）；
- 环境板无人：写 `There are no people in this plate.` 一类句子；
- 多视图设定板自然描述 `<Subject 1>`，不用提分格/白底；
- 手部/小物：先抽源片 3–4 个时间点核对真实姿势再写，别写源片里没有的动作；可抄官方加强句；
- 声音段固定：`Preserve the source audio track exactly as recorded; no added music or effects.`，`non_diegetic_music: None.`

**≥15s 分窗节拍**：用 ` || `（可跨行）或 ` | ` 分隔每一窗的提示词；窗数比节拍多时重复最后一拍。

---

## 已知行为 / FAQ

- **参考图动态槽 optional**：只接 2 张（或 Ctrl+B 忽略某张）也能提交，不会再报 `Required input is missing: reference_N`（旧版此 bug 已修）。注意忽略后 `<Picture N>` 按实际接通的重新编号，提示词要同步改。
- **输出尺寸**：源 864×480 → 输出 2592×1440（按 32 对齐 pad 到 896×512 → stage2 2688×1536 → 裁回 3× 原尺寸）。与官方链路的 2560×1440 略不同。
- **5s 单窗**：124 帧会自动落在 `window_frames=141` 单窗里（日志有 `collapses to a single pass` 提示，正常）。
- **耗时**：主要看显卡；显存预算只影响流式（预算 8gb 只慢 3–4%，成片与 16gb 逐像素一致：362 帧 PSNR=inf / SSIM=1.000000）。
- **旧语义迁移**：旧版下拉里填的是「给 tela 的预算」，新版填的是「你的显卡显存」——旧工作流里存的 `16gb` 现在按“16GB 卡”算（→ `13gb` 预算）；想恢复原预算：20GB 卡选 `20gb`（→17gb）或 `auto`。
- **提示词不是万能的**：480p 源片里只有十几像素的手指，没参考图时细节有上限；手/小物要更稳，就给构图一致的手部特写当 `<Picture N>` 并点名。
- **模型名不同**：节点下拉填的具体文件名带子目录（如 `MiniMax-H3\...`）；你本机目录不同就改选下拉里的实际文件，或改回 `auto`。
- 每次运行会在 `ComfyUI/temp/p1_tela_*` 留一份 `out.mp4` + 参考 PNG + `tela.log`（可手动删）。

---

## License / 致谢

- 本仓库代码（`tela_node.py` + `__init__.py`）：**MIT**，© 2026 P1_ShiGuang
- **tela**：sfumato-ai/tela（BUSL-1.1：个人 / 学术 / 年营收 <$1M 免费；其它商用需授权）；tela 引擎本身不随本仓库分发
- **TaoMate-RefVSR**：TaoLiveAIGC（TaoLiveAIGC/TaoMate-RefVSR）；底模 **MiniMax-H3**（MiniMax H3 Community License，研究/演示，禁止商用）
- 配套分块放大器节点：https://github.com/P1-ShiGuang/ComfyUI-P1-TaoMateBridge
