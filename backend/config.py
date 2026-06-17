"""配置管理 — 从环境变量读取 API Key 和服务端点"""

import os

# MiMo ASR 配置
MIMO_API_KEY = os.environ.get("MIMO_API_KEY", "tp-cwcs7uoz9ejtwpt4h7pagtgt17gustlyktcbrwc7t7cwyngn")
MIMO_BASE_URL = os.environ.get("MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
MIMO_ASR_MODEL = "mimo-v2.5-asr"

# LLM 配置 (使用 Claude Code 的 API 代理，模型用 deepseek-v4-flash)
LLM_API_KEY = os.environ.get("LLM_API_KEY", "sk-n5YUVFbwedO9pfVZu3SqZKFRWPne8ffO0cTEB27VZr5Ezy9l")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://124.223.18.20:3000/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-v4-flash")

# 数据存储路径
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))

# 支持的语言
SUPPORTED_LANGUAGES = ["auto", "zh", "en"]

# 支持上传的 MIME 类型 → 扩展名
SUPPORTED_MIME_TYPES = {
    "audio/wav": "wav",
    "audio/wave": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/aac": "aac",
    "audio/x-aac": "aac",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/ogg": "ogg",
    "audio/opus": "opus",
    "audio/webm": "webm",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
}

# 需要转换为 WAV 才能送 ASR 的格式
NEEDS_CONVERSION = {"aac", "m4a", "ogg", "opus", "webm", "flac"}

MAX_AUDIO_SIZE_MB = 10  # Base64 编码后上限
