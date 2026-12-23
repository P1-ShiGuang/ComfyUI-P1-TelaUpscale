"""P1_TelaTaoMateUpscale (V3 schema / autogrow) — 在 ComfyUI 里用 tela 引擎跑 TaoMate-RefVSR 2K 参考超分（可移植版）。

V3 版：参考图用 io.Autogrow 动态槽（reference_1..9：接几张显示几张，自动多给 1 个空槽）。

TaoMate 的权重 + 方法，tela 的引擎（C++/CUDA）。本节点只做三件事：
  1) 从 ComfyUI 的 models 目录里选模型（folder_paths 下拉；默认 "auto" 自动挑标准文件）；
  2) 把输入落盘（源片取原文件；参考图/首帧→PNG；提示词→txt）；
  3) 起 tela.exe render 子进程跑完整条命令，把输出的 mp4 作为 VIDEO 交给下游。

模型全部来自 **ComfyUI 自己的模型文件夹**（不复制、不硬链接、不写死 E:\\tela_models）：
  diffusion_models  ← DiT（默认自动挑 *ref2va*pruned*int8_convrot*）
  text_encoders     ← 文本编码器（默认自动挑 qwen3vl*minimax_h3*int4，quant→w4a8）
  vae               ← 视频 VAE 编码 / 解码 / 音频 VAE
  latent_upscale_models ← TaoMate-RefVSR upsampler（自动挑 *TaoMate*upsampler*）
  loras             ← TaoMate adapter LoRA（自动挑 *TaoMate*adapter*；或选 none）
tela.exe 自动找：widget tela_exe（非空则用它）→ 环境变量 TELA_EXE → PATH 里的 tela →
  %LOCALAPPDATA%\\tela\\bin\\tela.exe（官方 installer 位置）→ 任意 custom_nodes/*/.runtime/tela-*/bin/tela.exe（如 ComfyUI-Mie-Tela 自带的）。

显存：起 tela 之前先卸掉 ComfyUI 的模型、清缓存（tela 自己峰值 ~17/20 GiB）。
打断：轮询子进程时检查 ComfyUI 的 interrupt，点了取消会 kill tela。
"""
import gc
import glob
import io as _io
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import folder_paths
from comfy import model_management as mm
from typing_extensions import override
from comfy_api.latest import ComfyExtension, io, InputImpl

log = logging.getLogger("P1_Tela")

AUTO = "auto"
NONE = "none"
_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


# --------------------------------------------------------------------------------------
# 模型解析（ComfyUI folder_paths）
# --------------------------------------------------------------------------------------
def _names(category):
    try:
        return [n for n in folder_paths.get_filename_list(category)]
    except Exception as e:  # noqa: BLE001
        log.warning("[P1_Tela] folder_paths.%s failed: %s", category, e)
        return []


def _pick_auto(names, rules):
    """按规则（每组 tokens 需全部出现在小写文件名里）挑第一个命中的，多个候选取名字最短的。"""
    for rule in rules:
        hits = [n for n in names if all(t in n.lower() for t in rule)]
        if hits:
            return sorted(hits, key=lambda s: (len(s), s))[0]
    return None


_AUTO_RULES = {
    "checkpoint": [["ref2va", "pruned", "int8_convrot"], ["ref2va", "int8"], ["ref2va"]],
    "text_encoder": [["qwen3vl", "minimax_h3", "int4"], ["qwen3vl", "minimax_h3", "w4a8"],
                     ["qwen3vl", "minimax_h3", "int8"], ["qwen3vl", "minimax_h3"]],
    "video_vae": [["minimax_h3_video_vae", "fp16"], ["minimax_h3_video_vae"]],
    "video_vae_decode": [["minimax_h3_video_vae", "int8_convrot"], ["minimax_h3_video_vae", "int8"],
                         ["minimax_h3_video_vae"]],
    "audio_vae": [["minimax_h3_audio_vae"]],
    "upsampler": [["taomate", "upsampler"], ["taomate"]],
    "lora": [["taomate", "adapter"], ["taomate"]],
}

_CAT = {
    "checkpoint": "diffusion_models",
    "text_encoder": "text_encoders",
    "video_vae": "vae",
    "video_vae_decode": "vae",
    "audio_vae": "vae",
    "upsampler": "latent_upscale_models",
    "lora": "loras",
}

_MISSING_HINT = {
    "checkpoint": "需要 MiniMax-H3 Ref2VA 的 DiT（如 minimax_h3_ref2va_pruned_int8_convrot.safetensors），放到 models/diffusion_models/",
    "text_encoder": "需要 qwen3vl_32b_minimax_h3_int4.safetensors（tela pull ref2va --quant text=w4a8 或在 HF 下载），放到 models/text_encoders/",
    "video_vae": "需要 minimax_h3_video_vae_fp16.safetensors（MiniMax-H3 原始模型自带），放到 models/vae/",
    "video_vae_decode": "需要 minimax_h3_video_vae_int8_convrot.safetensors，放到 models/vae/",
    "audio_vae": "需要 minimax_h3_audio_vae_fp32.safetensors，放到 models/vae/",
    "upsampler": "需要 TaoMate-RefVSR 的 upsampler（TaoMate-RefVSR-upsampler.safetensors），放到 models/latent_upscale_models/",
    "lora": "需要 TaoMate-RefVSR 的 adapter.safetensors（hf: TaoLiveAIGC/TaoMate-RefVSR adapter.safetensors），放到 models/loras/；或把 lora 选 none",
}


def _resolve_weight(role, selection, required=True):
    """把 widget 选择解析成 (显示名, 绝对路径)。selection='auto' 用规则挑；'none' 返回 (None, None)。"""
    if not required and (selection is None or selection == NONE):
        return None, None
    category = _CAT[role]
    names = _names(category)
    name = _pick_auto(names, _AUTO_RULES[role]) if (not selection or selection == AUTO) else selection
    if not name:
        raise FileNotFoundError(
            f"P1_Tela: 在 ComfyUI 的 models/{category}/ 里找不到 {role}。\n{_MISSING_HINT[role]}")
    if name not in names:
        raise FileNotFoundError(
            f"P1_Tela: 选择的 {role}『{name}』不在 models/{category}/ 列表里（换机器了？）。\n"
            f"请在下拉里重选，或设成 auto。{_MISSING_HINT[role]}")
    path = folder_paths.get_full_path_or_raise(category, name)
    return name, Path(path).resolve()


def _quant_for(role, name):
    """按所选文件名推 tela 的 --quant 类型（避免 int8/w4a8 混配）。"""
    n = (name or "").lower()
    if role == "dit":
        for tok in ("w4a8", "w4a4", "nvfp4a8", "nvfp4", "int8", "bf16"):
            if tok in n:
                return tok
        return "int8"
    if role == "text":
        for tok, q in (("int4", "w4a8"), ("w4a8", "w4a8"), ("w4a16", "w4a16"), ("int8", "int8"),
                       ("nvfp4", "nvfp4"), ("bf16", "bf16")):
            if tok in n:
                return q
        return "auto"
    if role == "vae_dec":
        for tok, q in (("int8", "int8"), ("int4", "int4"), ("fp16", "fp16"), ("bf16", "fp16")):
            if tok in n:
                return q
        return "int8"
    return "auto"


# --------------------------------------------------------------------------------------
# tela.exe 定位
# --------------------------------------------------------------------------------------
def resolve_tela_exe(explicit=""):
    tried = []
    if explicit and explicit.strip():
        p = Path(explicit.strip().strip('"'))
        if p.is_file():
            return p
        raise FileNotFoundError(f"P1_Tela: tela_exe 指向的文件不存在：{p}")
    env = os.environ.get("TELA_EXE")
    if env:
        tried.append(env)
        if Path(env).is_file():
            return Path(env)
    w = shutil.which("tela") or shutil.which("tela.exe")
    if w:
        tried.append(w)
        return Path(w)
    local = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    tried.append(os.path.join(local, "tela", "bin", "tela.exe"))
    if os.path.isfile(tried[-1]):
        return Path(tried[-1])
    base = os.path.dirname(os.path.abspath(folder_paths.__file__))
    cands = sorted(glob.glob(os.path.join(base, "custom_nodes", "*", ".runtime", "tela-*", "bin", "tela.exe")))
    tried.extend(cands)
    for c in cands:
        if os.path.isfile(c):
            return Path(c)
    raise FileNotFoundError(
        "P1_Tela: 找不到 tela.exe。装一个（https://github.com/sfumato-ai/tela ："
        "irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex）"
        "或装 ComfyUI-Mie-Tela 插件（自带 runtime），或在节点的 tela_exe 里填路径。\n"
        "已尝试：" + "; ".join(tried))


# --------------------------------------------------------------------------------------
# 输入落盘
# --------------------------------------------------------------------------------------
def _save_image(image, path: Path) -> None:
    t = image[0] if image.dim() == 4 else image
    arr = (t.detach().float().cpu().clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    Image.fromarray(arr).save(str(path))


def _video_source(video, work: Path) -> Path:
    src = None
    try:
        if hasattr(video, "get_stream_source"):
            src = video.get_stream_source()
    except Exception as e:  # noqa: BLE001
        log.warning("[P1_Tela] get_stream_source failed: %s", e)
    if isinstance(src, (str, os.PathLike)) and os.path.isfile(str(src)):
        return Path(src)
    if isinstance(src, _io.BytesIO):
        out = work / "source.mp4"
        src.seek(0)
        out.write_bytes(src.read())
        return out
    out = work / "source.mp4"
    if hasattr(video, "save_to"):
        from comfy_api.latest import Types
        video.save_to(str(out), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO)
        if out.is_file() and out.stat().st_size > 0:
            return out
    raise RuntimeError("P1_Tela: 拿不到源视频文件路径（请用 Load Video 节点接 video 输入）。")


# --------------------------------------------------------------------------------------
# 命令行
# --------------------------------------------------------------------------------------
def _norm_vram_budget(value) -> str:
    """规范化 --vram-budget：tela 只认 auto / <N>mb / <N>gb（小写）。
    8、8G、8gb、8GB → 8gb；8192m、8192mb → 8192mb；auto → auto。
    格式不认识就直接报清楚（免得 tela 起了 3 秒才回一句英文报错）。"""
    s = str(value or "").strip().lower().replace(" ", "")
    if not s or s == AUTO:
        return AUTO
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(?:gb?|)", s)
    if m:
        return f"{m.group(1)}gb"
    m = re.fullmatch(r"(\d+(?:\.\d+)?)mb?", s)
    if m:
        return f"{m.group(1)}mb"
    raise ValueError(
        f"P1_Tela: vram_budget『{value}』格式不对。填 16gb / 12gb / 8gb / 8192mb / auto（小写带单位），或直接下拉选。")


# 传给 tela 的显存预算 = 显卡显存总大小 − 3GB（统一给系统/桌面/ComfyUI 留 3GB）
_VRAM_HEADROOM_GB = 3.0
_VRAM_MIN_BUDGET_GB = 3.0


def _gpu_total_gb() -> float:
    """读当前 CUDA 卡的总显存（GiB，四舍五入到整 GB）。"""
    if not torch.cuda.is_available():
        raise ValueError("P1_Tela: vram_budget=auto 但检测不到 CUDA 显卡；请在下拉里手动选你的显卡显存（如 16gb），或用 vram_custom_gb 填数字。")
    mib = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024 * 1024)
    return float(round(mib / 1024.0))


def _effective_vram_budget(choice, custom_gb=0.0) -> str:
    """vram_budget 的值 = 显卡显存总大小（auto=自动读显卡；下拉选；或 vram_custom_gb 自定义填）。
    三种来源一律减 3GB 作为 tela 的 --vram-budget：
    20GB卡→17gb；16GB→13gb；12GB→9gb；10GB→7gb；8GB→5gb；6GB→3gb。"""
    if custom_gb is not None and float(custom_gb) > 0:
        total = float(custom_gb)
    else:
        s = str(choice if choice is not None else AUTO).strip().lower().replace(" ", "")
        if not s or s == AUTO:
            total = _gpu_total_gb()
        else:
            m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:gb?|g)?", s)
            if not m:
                raise ValueError(f"P1_Tela: vram_budget『{choice}』看不懂，请下拉选显卡显存或选 auto；也可用 vram_custom_gb 填数字。")
            total = float(m.group(1))
    budget = int(max(_VRAM_MIN_BUDGET_GB, total - _VRAM_HEADROOM_GB))
    return f"{budget}gb"


def build_tela_command(*, tela_exe, models_root, source, refs, first_frame, prompt_text,
                       checkpoint, text_encoder, video_vae, video_vae_decode, audio_vae,
                       upsampler, lora, lora_strength=1.0, quant_dit="auto", quant_text="auto",
                       quant_vae_dec="auto", scale=3.0, denoise=0.5, steps=2, seed=42,
                       window_frames=141, window_overlap=39, window_blend="warmup",
                       window_rope="local", spark="on", vram_budget="16gb",
                       extra_options="", size="2560x1440"):
    """拼 tela render 命令行（不执行）。所有模型都用绝对路径（tela 接受 --lora 全路径:强度）。"""
    q_dit = quant_dit if quant_dit and quant_dit != AUTO else _quant_for("dit", Path(checkpoint).name)
    q_text = quant_text if quant_text and quant_text != AUTO else _quant_for("text", Path(text_encoder).name)
    q_vdec = quant_vae_dec if quant_vae_dec and quant_vae_dec != AUTO else _quant_for("vae_dec", Path(video_vae_decode).name)

    cmd = [str(tela_exe), "render",
           "--models", str(models_root),
           "--checkpoint", str(checkpoint),
           "--text-encoder", str(text_encoder),
           "--video-vae", str(video_vae),
           "--video-vae-decode", str(video_vae_decode),
           "--audio-vae", str(audio_vae),
           "--quant", f"dit={q_dit}", "--quant", f"text={q_text}", "--quant", f"vae-video-dec={q_vdec}",
           "--latent-upscaler", f"{upsampler}:x{float(scale):g}"]
    spec = f"{upsampler}:x{float(scale):g}"
    if abs(float(denoise) - 0.5) > 1e-9 or int(steps) != 2:
        spec += f":denoise={float(denoise):g}:steps={int(steps)}"
    cmd[cmd.index("--latent-upscaler") + 1] = spec
    if lora:
        cmd += ["--lora", f"{lora}:{float(lora_strength):g}"]
    cmd += ["--spark", "on" if spark != "off" else "off"]
    if int(window_frames) > 0:
        if spark != "off":
            cmd += ["--spark-reblock-reuse", "off"]
        cmd += ["--window-frames", str(int(window_frames)),
                "--window-overlap", str(int(window_overlap)),
                "--window-blend", str(window_blend),
                "--window-rope", str(window_rope)]
    cmd += ["--canvas", str(source)]
    for r in refs:
        cmd += ["--ref", str(r)]
    if first_frame:
        cmd += ["--first-frame", str(first_frame)]
    cmd += ["--prompt", "@" + str(prompt_text),
            "--size", size,
            "--seed", str(int(seed)),
            "--steps", "2",
            "--vram-budget", _norm_vram_budget(vram_budget),
            "--preview", "off"]
    extras = [ln.strip() for ln in (extra_options or "").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if extras:
        import shlex
        for ln in extras:
            cmd += shlex.split(ln, posix=False)
    return cmd


def _model_widgets():
    """下拉选项：auto + 各 folder_paths 列表。"""
    def opts(cat):
        return [AUTO] + _names(cat)
    return opts


# --------------------------------------------------------------------------------------
# 节点
# --------------------------------------------------------------------------------------


class P1_TelaTaoMateUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        opts = _model_widgets()
        return io.Schema(
            node_id="P1_TelaTaoMateUpscale",
            display_name="P1_Tela超分(TaoMate 2K·滑窗+首帧)",
            category="P1_时光",
            description="TaoMate-RefVSR 2K 参考引导超分（tela 引擎）：源片→参考图精修+放大，支持时间滑窗长片与高清首帧。",
            inputs=[
                io.Video.Input("video", tooltip="源视频（Load Video）"),
                io.Autogrow.Input(
                    "reference_images", optional=True,
                    tooltip="参考图 <Picture 1..N>（最多 9 张）：接几张就显示几张，自动多留一个空槽",
                    template=io.Autogrow.TemplateNames(
                        input=io.Image.Input("reference", optional=True, tooltip="参考图（<Picture N> 按槽位顺序对应）"),
                        names=[f"reference_{i}" for i in range(1, 10)], min=3)),
                io.String.Input("prompt", multiline=True, default="", dynamic_prompts=False),
                # --- TaoMate 模型（auto=自动挑标准文件；也可下拉指定）---
                io.Combo.Input("checkpoint", options=opts("diffusion_models"), default=AUTO, tooltip="DiT 主模型（Ref2VA）"),
                io.Combo.Input("text_encoder", options=opts("text_encoders"), default=AUTO),
                io.Combo.Input("video_vae", options=opts("vae"), default=AUTO, tooltip="视频 VAE（编码，默认 fp16）"),
                io.Combo.Input("video_vae_decode", options=opts("vae"), default=AUTO, tooltip="视频 VAE（解码，默认 int8_convrot）"),
                io.Combo.Input("audio_vae", options=opts("vae"), default=AUTO),
                io.Combo.Input("upsampler", options=opts("latent_upscale_models"), default=AUTO, tooltip="TaoMate-RefVSR upsampler"),
                io.Combo.Input("lora", options=[AUTO, NONE] + _names("loras"), default=AUTO, tooltip="TaoMate adapter LoRA"),
                io.Float.Input("lora_strength", default=1.0, min=0.0, max=2.0, step=0.05),
                # --- 采样 / 加速 ---
                io.Float.Input("scale", default=3.0, min=1.0, max=4.0, step=0.05),
                io.Float.Input("denoise", default=0.5, min=0.01, max=1.0, step=0.01),
                io.Int.Input("steps", default=2, min=1, max=2),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Combo.Input("spark", options=["on", "off"], default="on", tooltip="Spark 稀疏注意力"),
                io.Combo.Input("vram_budget", options=["auto", "24gb", "20gb", "16gb", "12gb", "10gb", "8gb", "6gb", "4gb"], default="auto",
                               tooltip="选你的显卡显存总大小（24gb/20gb/16gb/12gb/10gb/8gb/6gb），auto=自动检测你的显卡。节点统一减 3GB 后传给 tela（如 16GB 卡→13gb 预算，留 3GB 给系统），不需要自己算"),
                # --- 时间窗口（15s 长片）：0/0 = 单窗 ---
                io.Int.Input("window_frames", default=141, min=0, max=100000,
                             tooltip="时间窗帧数（17k+5 合法，如 141）；0=单窗整条（仅适合 ≤5s）"),
                io.Int.Input("window_overlap", default=39, min=0, max=100000),
                io.Combo.Input("window_blend", options=["warmup", "auto", "average", "pin"], default="warmup"),
                io.Combo.Input("window_rope", options=["local", "global"], default="local"),
                # --- 高级 ---
                io.Combo.Input("quant_dit", options=["auto", "int8", "bf16", "w4a8", "w4a4", "nvfp4", "nvfp4a8"], default=AUTO),
                io.Combo.Input("quant_text", options=["auto", "w4a8", "int4", "int8", "w4a16", "bf16", "nvfp4"], default=AUTO),
                io.Combo.Input("quant_vae_dec", options=["auto", "int8", "fp16", "int4"], default=AUTO),
                io.String.Input("extra_options", multiline=True, default="", dynamic_prompts=False,
                                tooltip="原样透传给 tela 的额外参数，一行一个，如 --crf 14"),
                io.Image.Input("first_frame", optional=True, tooltip="可选：高清首帧（--first-frame）"),
                io.String.Input("tela_exe", default="", optional=True,
                                tooltip="留空=自动找（TELA_EXE→PATH→%LOCALAPPDATA%\\tela→Mie-Tela .runtime）"),
                io.Float.Input("vram_custom_gb", default=0.0, min=0.0, max=256.0, step=0.5,
                               tooltip="自定义显卡显存 GB（如 13 或者 12.5）；填了(>0)就优先于上面的下拉/auto，同样自动减 3GB。不用就留 0"),
            ],
            outputs=[io.Video.Output(display_name="video")],
        )

    @classmethod
    def execute(cls, video, reference_images=None, prompt="", checkpoint=AUTO,
                text_encoder=AUTO, video_vae=AUTO, video_vae_decode=AUTO, audio_vae=AUTO,
                upsampler=AUTO, lora=AUTO, lora_strength=1.0, scale=3.0, denoise=0.5, steps=2,
                seed=42, spark="on", vram_budget="auto", window_frames=141, window_overlap=39,
                window_blend="warmup", window_rope="local", quant_dit=AUTO, quant_text=AUTO,
                quant_vae_dec=AUTO, extra_options="", first_frame=None, tela_exe="",
                vram_custom_gb=0.0) -> io.NodeOutput:
        if window_frames and window_overlap >= window_frames:
            raise ValueError("P1_Tela: window_overlap 必须小于 window_frames")
        vram_eff = _effective_vram_budget(vram_budget, vram_custom_gb)

        # autogrow dict：{reference_1: IMAGE, ...} → 按数字序收集
        ref_list = []
        if reference_images:
            def _idx(k):
                mm_ = re.search(r"(\d+)$", str(k))
                return int(mm_.group(1)) if mm_ else 0
            for k in sorted(reference_images.keys(), key=_idx):
                img = reference_images[k]
                if img is not None:
                    ref_list.append(img)
        if not ref_list:
            raise ValueError("P1_Tela: 至少接 1 张参考图（reference_1 起）。")

        tela = resolve_tela_exe(tela_exe)
        ck_name, ckpt = _resolve_weight("checkpoint", checkpoint)
        te_name, te = _resolve_weight("text_encoder", text_encoder)
        vv_name, vv = _resolve_weight("video_vae", video_vae)
        vd_name, vd = _resolve_weight("video_vae_decode", video_vae_decode)
        av_name, av = _resolve_weight("audio_vae", audio_vae)
        up_name, up = _resolve_weight("upsampler", upsampler)
        lora_name, lora_path = _resolve_weight("lora", lora, required=False)
        models_root = folder_paths.models_dir

        work = Path(tempfile.mkdtemp(prefix="p1_tela_", dir=folder_paths.get_temp_directory()))
        log_path = work / "tela.log"

        source = _video_source(video, work)
        refs = []
        for i, img in enumerate(ref_list, 1):
            p = work / f"ref_{i}.png"
            _save_image(img, p)
            refs.append(p)
        ff_path = None
        if first_frame is not None:
            ff_path = work / "first_frame.png"
            _save_image(first_frame, ff_path)
        prompt_path = work / "prompt.txt"
        prompt_path.write_text(prompt or "", encoding="utf-8")
        out_path = work / "out.mp4"

        cmd = build_tela_command(
            tela_exe=tela, models_root=models_root, source=source, refs=refs, first_frame=ff_path,
            prompt_text=prompt_path, checkpoint=ckpt, text_encoder=te, video_vae=vv,
            video_vae_decode=vd, audio_vae=av, upsampler=up, lora=lora_path,
            lora_strength=lora_strength, quant_dit=quant_dit, quant_text=quant_text,
            quant_vae_dec=quant_vae_dec, scale=scale, denoise=denoise, steps=steps, seed=seed,
            window_frames=window_frames, window_overlap=window_overlap, window_blend=window_blend,
            window_rope=window_rope, spark=spark, vram_budget=vram_eff, extra_options=extra_options)
        cmd += ["-o", str(out_path)]

        logging.info("[P1_Tela] 模型: DiT=%s | TE=%s | VAE=%s/%s | audio=%s | upsampler=%s | lora=%s(%s) | 参考图=%d 张",
                     ck_name, te_name, vv_name, vd_name, av_name, up_name,
                     lora_name or "none", f"{float(lora_strength):g}", len(refs))
        logging.info("[P1_Tela] 显存预算: 显卡=%s → --vram-budget %s（统一留 3GB）",
                     f"自定义 {float(vram_custom_gb):g}GB" if (vram_custom_gb and float(vram_custom_gb) > 0)
                     else ("自动" if str(vram_budget).strip().lower() == AUTO else str(vram_budget)), vram_eff)
        logging.info("[P1_Tela] tela=%s | 工作目录 %s（日志 tela.log）", tela, work)
        logging.info("[P1_Tela] 命令: %s", " ".join(f'"{c}"' if " " in c else c for c in cmd))

        mm.throw_exception_if_processing_interrupted()
        gc.collect()
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
        torch.cuda.empty_cache()

        t0 = time.time()
        with log_path.open("wb") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                    creationflags=_CREATE_NO_WINDOW)
            try:
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        break
                    mm.throw_exception_if_processing_interrupted()
                    time.sleep(1.0)
            except BaseException:
                log.warning("[P1_Tela] 打断，kill tela (pid %s)", proc.pid)
                try:
                    proc.kill()
                    proc.wait(timeout=15)
                except Exception:  # noqa: BLE001
                    pass
                raise
        dt = time.time() - t0
        tail_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        log.info("[P1_Tela] tela 结束 rc=%s 用时 %.1fs", rc, dt)
        for line in tail_lines:
            if any(k in line for k in ("peak", "render ·", "refvsr", "context_window", "window_step",
                                       "error", "Error", "ERROR", "stages", "model ", "quant")):
                log.info("[P1_Tela][tela] %s", line)
        if rc != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            raise RuntimeError(f"P1_Tela: tela 失败 rc={rc}（日志 {log_path}）\n" + "\n".join(tail_lines))
        log.info("[P1_Tela] 输出 %s (%.1f MB)", out_path, out_path.stat().st_size / 2**20)
        return io.NodeOutput(InputImpl.VideoFromFile(str(out_path)))


class P1TelaExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [P1_TelaTaoMateUpscale]


async def comfy_entrypoint() -> P1TelaExtension:
    return P1TelaExtension()
