import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import yaml

import folder_paths

from .paths import (
    MODELS_ROOT,
    RUNTIME_ROOT,
    default_prompt_wav,
    ensure_layout,
    list_voices,
    voice_wav_path,
)


ENGINE_CACHE: Dict[Tuple[str, str], object] = {}
_TAG_RE = re.compile(r"<\|(/?)([A-Za-z0-9_\-]+)\|>")
_EMO_SET = {
    "happy",
    "sad",
    "angry",
    "surprise",
    "fear",
    "disgust",
    "neutral",
    "concern",
    "disdain",
    "psychology",
    "serious",
    "blue",
    "unknown",
    "LAUGH_SPAN",
    "CRY_SPAN",
    "EMPH",
}

# 与 Studio WebUI「风格控制」面板一致（bootstrap.py EMO_CHIPS / SPAN_CHIPS / PARA_CHIPS）
EMO_WRAP_OPTIONS = [
    "无",
    "高兴|happy",
    "难过|sad",
    "生气|angry",
    "惊讶|surprise",
    "害怕|fear",
    "厌恶|disgust",
    "严肃|serious",
    "关切|concern",
    "忧郁|blue",
    "轻蔑|disdain",
    "中性|neutral",
    "心理活动|psychology",
    "不指定|unknown",
    "笑着说|LAUGH_SPAN",
    "哭着说|CRY_SPAN",
    "强调|EMPH",
]

PARA_INSERT_OPTIONS = [
    "无",
    "笑|LAUGH",
    "叹气|SIGH",
    "呼吸|BREATH",
    "哭|CRY",
    "咳嗽|COUGH",
    "嗯|Uhm",
    "拖长音|ELONG",
    "重复|RPT",
]


def _tag_from_option(option: str):
    if not option or option == "无":
        return None
    if "|" in option:
        return option.split("|", 1)[1]
    return option


def _resolve_path(root: str, p: str) -> str:
    path = Path(p)
    if path.is_absolute():
        return str(path)
    return str(Path(root) / p)


def _ensure_runtime_paths():
    third_party = os.path.join(RUNTIME_ROOT, "third_party")
    matcha = os.path.join(third_party, "Matcha-TTS")
    for p in [RUNTIME_ROOT, third_party, matcha]:
        if p not in sys.path:
            sys.path.insert(0, p)


def _load_engine(model_mode: str, device_pref: str):
    ensure_layout()
    _ensure_runtime_paths()
    from pilot_voice.engine import InferenceEngine

    cfg_name = "infer_pilot_tts.yaml" if model_mode == "base" else "infer_pilot_tts_instruct.yaml"
    ckpt_name = "pilot_tts.pt" if model_mode == "base" else "pilot_tts_instruct.pt"

    cfg_path = os.path.join(RUNTIME_ROOT, "configs", cfg_name)
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["checkpoint_path"] = os.path.join(MODELS_ROOT, ckpt_name)
    config["model"]["pretrain_path"] = os.path.join(MODELS_ROOT, "Qwen3-0.6B")
    config["model"]["w2v_path"] = os.path.join(MODELS_ROOT, "w2v-bert-2.0")
    config["model"]["w2v_stats_path"] = os.path.join(MODELS_ROOT, "wav2vec2bert_stats.pt")
    config["tokenizer"]["path"] = os.path.join(RUNTIME_ROOT, "tokenizer")
    config["vocoder"]["model_dir"] = os.path.join(MODELS_ROOT, "Fun-CosyVoice3-0.5B")
    config["spk_embedding"]["campplus_path"] = os.path.join(
        MODELS_ROOT, "Fun-CosyVoice3-0.5B", "campplus.onnx"
    )
    if "prompt_codecs" in config:
        config["prompt_codecs"]["vq_root"] = os.path.join(RUNTIME_ROOT, "assert", "vq")
        config["prompt_codecs"]["wav_root"] = os.path.join(RUNTIME_ROOT, "assert", "wav")

    if device_pref == "cuda":
        device = torch.device("cuda")
    elif device_pref == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return InferenceEngine(config, device)


def _make_chunks(text: str, max_len: int = 60):
    units, buf, emo = [], [], [None]

    def flush():
        s = "".join(buf).strip()
        if s:
            units.append((s, emo[-1]))
        buf.clear()

    i, n = 0, len(text)
    while i < n:
        m = _TAG_RE.match(text, i)
        if m:
            slash, name = m.group(1), m.group(2)
            if name in _EMO_SET:
                flush()
                if slash:
                    if len(emo) > 1:
                        emo.pop()
                else:
                    emo.append(name)
            else:
                buf.append(m.group(0))
            i = m.end()
            continue
        ch = text[i]
        buf.append(ch)
        if ch in "。！？；!?;\n":
            flush()
        i += 1
    flush()

    refined = []
    for s, e in units:
        if len(s) <= max_len or "<|" in s:
            refined.append((s, e))
            continue
        b = ""
        for piece in re.split(r"(?<=[，,、])", s):
            if len(b) + len(piece) <= max_len:
                b += piece
            else:
                if b:
                    refined.append((b.strip(), e))
                while len(piece) > max_len:
                    refined.append((piece[:max_len], e))
                    piece = piece[max_len:]
                b = piece
        if b.strip():
            refined.append((b.strip(), e))

    chunks, cb, ce = [], "", None

    def emit():
        nonlocal cb
        if cb:
            chunks.append(f"<|{ce}|>{cb}<|/{ce}|>" if ce else cb)
        cb = ""

    for s, e in refined:
        if e != ce or len(cb) + len(s) > max_len:
            emit()
            ce = e
            cb = s
        else:
            cb += s
    emit()
    return chunks or [text.strip()]


def _apply_wrap(text: str, tag: str) -> str:
    text = text.strip()
    if not tag:
        return text
    return f"<|{tag}|>{text}<|/{tag}|>"


def _apply_para(text: str, tag: str, position: str) -> str:
    if not tag:
        return text
    token = f"<|{tag}|>"
    if position == "句首":
        return f"{token}{text}"
    if position == "句末":
        return f"{text}{token}"
    return f"{text}{token}"


def _voice_choices():
    voices = list_voices()
    return ["prompt (默认)"] + voices


def _audio_to_comfy(wav: np.ndarray, sr: int):
    waveform = torch.from_numpy(wav.astype(np.float32))
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    return {"waveform": waveform, "sample_rate": int(sr)}


class PilotTTSStudioEngineLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "share_vocoder": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("PILOTTTS_ENGINE",)
    RETURN_NAMES = ("engine_bundle",)
    FUNCTION = "load"
    CATEGORY = "audio/PilotTTS-Studio"

    def load(self, device, share_vocoder):
        key = (RUNTIME_ROOT, MODELS_ROOT, device)
        if key in ENGINE_CACHE:
            return (ENGINE_CACHE[key],)

        base = _load_engine("base", device)
        instruct = _load_engine("instruct", device)
        if share_vocoder:
            instruct.cosyvoice = base.cosyvoice
            instruct.spk_extractor = base.spk_extractor
            instruct._vocoder_lock = base._vocoder_lock

        bundle = {"runtime_root": RUNTIME_ROOT, "models_root": MODELS_ROOT, "base": base, "instruct": instruct}
        ENGINE_CACHE[key] = bundle
        return (bundle,)


class PilotTTSStudioStyleControl:
    """对应 Studio 右侧「风格控制」：情感包裹 + 副语言插入。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "太好笑了，我真忍不住。",
                    },
                ),
                "emotion_wrap": (EMO_WRAP_OPTIONS, {"default": "无"}),
                "para_tag": (PARA_INSERT_OPTIONS, {"default": "无"}),
                "para_position": (["句末", "句首"], {"default": "句末"}),
            },
            "optional": {
                "styled_text": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("styled_text",)
    FUNCTION = "build"
    CATEGORY = "audio/PilotTTS-Studio"

    def build(self, text, emotion_wrap, para_tag, para_position, styled_text=None):
        out = (styled_text if styled_text is not None else text).strip()
        emo = _tag_from_option(emotion_wrap)
        para = _tag_from_option(para_tag)
        if emo:
            out = _apply_wrap(out, emo)
        out = _apply_para(out, para, para_position)
        return (out,)


class PilotTTSStudioStyleWrap:
    """给文本中某一段加情感/语气标签（对应 Studio「选中文字后点击」）。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "forceInput": True}),
                "segment": ("STRING", {"default": "真好笑"}),
                "emotion_wrap": (EMO_WRAP_OPTIONS, {"default": "高兴|happy"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("styled_text",)
    FUNCTION = "wrap"
    CATEGORY = "audio/PilotTTS-Studio"

    def wrap(self, text, segment, emotion_wrap):
        tag = _tag_from_option(emotion_wrap)
        if not tag or not segment:
            return (text,)
        wrapped = f"<|{tag}|>{segment}<|/{tag}|>"
        if segment in text:
            return (text.replace(segment, wrapped, 1),)
        return (f"{text}{wrapped}",)


class PilotTTSStudioSynthesize:
    @classmethod
    def INPUT_TYPES(cls):
        voices = _voice_choices()
        return {
            "required": {
                "engine_bundle": ("PILOTTTS_ENGINE",),
                "text": ("STRING", {"multiline": True, "forceInput": True}),
                "voice_name": (voices,),
                "language": ("STRING", {"default": "zh"}),
                "model_mode": (["auto", "base", "instruct"], {"default": "auto"}),
                "split_chunks": ("BOOLEAN", {"default": True}),
                "max_len": ("INT", {"default": 60, "min": 20, "max": 200, "step": 1}),
                "gap_seconds": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
                "save_audio": ("BOOLEAN", {"default": True}),
                "filename_prefix": ("STRING", {"default": "PilotTTS/pilottts_studio"}),
            },
            "optional": {
                "prompt_wav": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING", "STRING", "INT")
    RETURN_NAMES = ("audio", "saved_path", "used_model", "chunk_count")
    FUNCTION = "run"
    CATEGORY = "audio/PilotTTS-Studio"

    def run(
        self,
        engine_bundle,
        text,
        voice_name,
        language,
        model_mode,
        split_chunks,
        max_len,
        gap_seconds,
        save_audio,
        filename_prefix,
        prompt_wav=None,
    ):
        if prompt_wav:
            wav_path = os.path.abspath(prompt_wav)
        elif voice_name.startswith("prompt"):
            wav_path = default_prompt_wav()
        else:
            wav_path = voice_wav_path(voice_name)

        text = text.strip()
        has_tag = bool(_TAG_RE.search(text))
        if model_mode == "base":
            used = "base"
        elif model_mode == "instruct":
            used = "instruct"
        else:
            used = "instruct" if has_tag else "base"

        engine = engine_bundle[used]
        chunks = _make_chunks(text, max_len=max_len) if split_chunks else [text]

        wavs = []
        sr = int(engine.config["vocoder"].get("sample_rate", 24000))
        gap = np.zeros(int(gap_seconds * sr), dtype=np.float32)
        t0 = time.time()
        for i, ch in enumerate(chunks):
            _, speech = engine.synthesize(wav_path, ch, language=language)
            arr = speech.squeeze().cpu().numpy().astype(np.float32)
            wavs.append(arr)
            if i < len(chunks) - 1 and gap.size > 0:
                wavs.append(gap)
        final_wav = np.concatenate(wavs).astype(np.float32) if wavs else np.zeros(1, dtype=np.float32)

        saved_path = ""
        if save_audio:
            import soundfile as sf

            output_dir = folder_paths.get_output_directory()
            sub = filename_prefix.replace("\\", "/").strip("/")
            if "/" in sub:
                subdir, name = sub.rsplit("/", 1)
                out_dir = os.path.join(output_dir, subdir)
            else:
                out_dir, name = output_dir, sub
            os.makedirs(out_dir, exist_ok=True)
            ts = int(time.time())
            saved_path = os.path.join(out_dir, f"{name}_{ts}.wav")
            sf.write(saved_path, final_wav, sr)

        print(
            f"[PilotTTS-Studio] model={used} voice={voice_name} chunks={len(chunks)} "
            f"samples={final_wav.shape[-1]} elapsed={time.time()-t0:.2f}s"
        )
        return (_audio_to_comfy(final_wav, sr), saved_path, used, len(chunks))


class PilotTTSStudioVoicePath:
    @classmethod
    def INPUT_TYPES(cls):
        voices = _voice_choices()
        return {
            "required": {
                "voice_name": (voices,),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("voice_wav_path",)
    FUNCTION = "get_path"
    CATEGORY = "audio/PilotTTS-Studio"

    def get_path(self, voice_name):
        if voice_name.startswith("prompt"):
            return (default_prompt_wav(),)
        return (os.path.abspath(voice_wav_path(voice_name)),)


# 兼容旧工作流
PilotTTSStudioTextControl = PilotTTSStudioStyleControl

NODE_CLASS_MAPPINGS = {
    "PilotTTSStudioEngineLoader": PilotTTSStudioEngineLoader,
    "PilotTTSStudioStyleControl": PilotTTSStudioStyleControl,
    "PilotTTSStudioStyleWrap": PilotTTSStudioStyleWrap,
    "PilotTTSStudioTextControl": PilotTTSStudioTextControl,
    "PilotTTSStudioSynthesize": PilotTTSStudioSynthesize,
    "PilotTTSStudioVoicePath": PilotTTSStudioVoicePath,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PilotTTSStudioEngineLoader": "PilotTTS Studio - Load Engines",
    "PilotTTSStudioStyleControl": "PilotTTS Studio - 风格控制",
    "PilotTTSStudioStyleWrap": "PilotTTS Studio - 片段情感包裹",
    "PilotTTSStudioTextControl": "PilotTTS Studio - 风格控制 (旧名)",
    "PilotTTSStudioSynthesize": "PilotTTS Studio - Synthesize",
    "PilotTTSStudioVoicePath": "PilotTTS Studio - Voice Path",
}
