import os
import sys

import folder_paths

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from .paths import MODELS_ROOT, ensure_layout

ensure_layout()
folder_paths.add_model_folder_path("pilottts", MODELS_ROOT)

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

print(f"✅ ComfyUI-PilotTTS-Studio loaded (models: {MODELS_ROOT})")
