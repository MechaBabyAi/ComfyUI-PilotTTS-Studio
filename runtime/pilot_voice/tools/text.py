PUNCS = set(
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    "\uff02\uff03\uff04\uff05\uff06\uff07\uff08\uff09\uff0a\uff0b\uff0c\uff0d\uff0f"
    "\uff1a\uff1b\uff1c\uff1d\uff1e\uff20\uff3b\uff3c\uff3d\uff3e\uff3f\uff40\uff5b"
    "\uff5c\uff5d\uff5e\uff9f\uff60\uff62\uff63\uff64\u3000\u3001\u3003\u3008\u3009"
    "\u300a\u300b\u300c\u300d\u300e\u300f\u3010\u3011\u3014\u3015\u3016\u3017\u3018"
    "\u3019\u301a\u301b\u301c\u301d\u301e\u301f\u3030\u303e\u303f"
    "\u2013\u2014\u2018\u2019\u201b\u201c\u201d\u201e\u201f\u2026\u2027"
    "\ufe4f\ufe51\ufe54\u00b7\uff0e\uff01\uff1f\uff61\u3002"
)


import re

_TAG_RE = re.compile(r"(<\|[^>]*\|>)")
_NORMALIZER = None
_NORM_DISABLED = False


def _normalize_text(text):
    """数字/日期/符号 → 中文读法（如 123→一百二十三、第3章→第三章），
    并保护 <|happy|> / <|LAUGH|> 等标签不被改动。
    归一化器懒加载并缓存；任何失败都安全退回原文，绝不影响合成。"""
    global _NORMALIZER, _NORM_DISABLED
    if _NORM_DISABLED:
        return text
    if _NORMALIZER is None:
        try:
            import wetext
            _NORMALIZER = wetext.Normalizer()
        except Exception:
            _NORM_DISABLED = True
            return text
    out = []
    for seg in _TAG_RE.split(text):
        if not seg:
            continue
        if _TAG_RE.fullmatch(seg):
            out.append(seg)  # 原样保留标签
        else:
            try:
                # 合并数字之间的空格（"1 23"→"123"），否则 wetext 会把带空格的
                # 数字误当英文读成 "one twenty three"。只合并“数字 空格 数字”，
                # 不影响“数字 空格 文字”（如“房间 3 号”）。
                seg = re.sub(r"(?<=\d)\s+(?=\d)", "", seg)
                out.append(_NORMALIZER.normalize(seg))
            except Exception:
                out.append(seg)
    return "".join(out)


def format_text_input(prompt_text, text, include_prompt=False, language="zh"):
    text = text.strip().replace("#3", ",")
    text = _normalize_text(text)
    body = f"<|{language}|>{text}"
    return f"<|0.00|>{body}<|0.02|>"
