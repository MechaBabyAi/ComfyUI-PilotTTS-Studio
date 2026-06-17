import os

import folder_paths

_EXT_ROOT = os.path.dirname(os.path.abspath(__file__))
RUNTIME_ROOT = os.path.join(_EXT_ROOT, "runtime")
MODELS_ROOT = os.path.join(folder_paths.models_dir, "pilottts")


def ensure_layout():
    os.makedirs(os.path.join(MODELS_ROOT), exist_ok=True)
    os.makedirs(os.path.join(RUNTIME_ROOT, "voices"), exist_ok=True)


def list_voices():
    voices_dir = os.path.join(RUNTIME_ROOT, "voices")
    if not os.path.isdir(voices_dir):
        return []
    names = []
    for name in sorted(os.listdir(voices_dir)):
        if name.lower().endswith(".wav"):
            names.append(os.path.splitext(name)[0])
    return names


def default_prompt_wav():
    return os.path.join(RUNTIME_ROOT, "assert", "prompt.wav")


def voice_wav_path(voice_name: str) -> str:
    return os.path.join(RUNTIME_ROOT, "voices", f"{voice_name}.wav")
