"""MiMo ASR 服务 — 封装小爱语音识别 API 调用 + 音频格式转换 + 静音分割并行识别"""

import base64
import os
import re
import subprocess
import tempfile
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from .config import MIMO_API_KEY, MIMO_BASE_URL, MIMO_ASR_MODEL, MAX_AUDIO_SIZE_MB


MIME_TO_EXT = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
}

# 分割参数
MIN_CHUNK_SEC = 30       # 每段最小 30 秒，避免切太碎
MAX_CHUNK_SEC = 300      # 每段最大 5 分钟，控制单次请求大小
SILENCE_THRESHOLD_DB = -32  # 静音判定阈值 (dB)
SILENCE_DURATION_SEC = 0.6   # 持续超过此秒数视为有效静音
MAX_WORKERS = 6             # 并行请求数


def convert_to_wav(src_path: str) -> str:
    """将任意音频转为 16kHz mono WAV，原地替换"""
    dst_path = src_path + ".converted.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", src_path, "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", dst_path],
        capture_output=True,
        check=True,
    )
    os.replace(dst_path, src_path)
    return src_path


def _get_audio_duration(audio_path: str) -> float:
    """获取音频时长（秒）"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def _detect_silence_positions(audio_path: str) -> list[float]:
    """检测静音区间，返回推荐分割点（秒）"""
    result = subprocess.run(
        ["ffmpeg", "-i", audio_path,
         "-af", f"silencedetect=n={SILENCE_THRESHOLD_DB}dB:d={SILENCE_DURATION_SEC}",
         "-f", "null", "-"],
        capture_output=True, text=True,
    )
    # 解析 stderr 中的 silence_start / silence_end
    starts = []
    ends = []
    for line in result.stderr.split("\n"):
        m = re.search(r"silence_start:\s*([\d.]+)", line)
        if m:
            starts.append(float(m.group(1)))
        m = re.search(r"silence_end:\s*([\d.]+)", line)
        if m:
            ends.append(float(m.group(1)))

    # 取每个静音区间中点作为分割点
    split_points = []
    for s, e in zip(starts, ends):
        mid = (s + e) / 2
        split_points.append(mid)

    return split_points


def _compute_chunk_boundaries(duration: float, silence_points: list[float]) -> list[tuple[float, float]]:
    """根据时长和静音点计算分段时间区间 [(start, end), ...]"""
    # 过滤掉太靠近首尾的静音点
    points = [p for p in silence_points if MIN_CHUNK_SEC < p < duration - MIN_CHUNK_SEC]

    # 直接按静音点切分
    boundaries = [0.0]
    for p in points:
        boundaries.append(p)
    boundaries.append(duration)

    # 合并过短的段到相邻段
    chunks = []
    i = 0
    while i < len(boundaries) - 1:
        start = boundaries[i]
        end = boundaries[i + 1]
        # 如果当前段太短且后面还有段，合并
        while end - start < MIN_CHUNK_SEC and i + 2 < len(boundaries):
            i += 1
            end = boundaries[i + 1]
        # 如果仍然太短（最后一段），也保留
        chunks.append((start, end))
        i += 1

    # 如果某段超过 MAX_CHUNK_SEC，均匀切分（无静音可用时）
    final_chunks = []
    for start, end in chunks:
        seg_dur = end - start
        if seg_dur <= MAX_CHUNK_SEC:
            final_chunks.append((start, end))
        else:
            n = int(seg_dur / MAX_CHUNK_SEC) + 1
            sub_dur = seg_dur / n
            for j in range(n):
                final_chunks.append((start + j * sub_dur, start + (j + 1) * sub_dur))

    return final_chunks


def _extract_chunk(src_path: str, start: float, end: float, chunk_dir: str, idx: int) -> str:
    """提取音频片段，返回片段路径"""
    chunk_path = os.path.join(chunk_dir, f"chunk_{idx:04d}.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", src_path, "-ss", str(start), "-t", str(end - start),
         "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", chunk_path],
        capture_output=True, check=True,
    )
    return chunk_path


def _read_audio_as_data_url(audio_path: str) -> str:
    """读取音频文件并转换为 data URL 格式"""
    ext = os.path.splitext(audio_path)[1].lstrip(".").lower()
    mime = MIME_TO_EXT.get(ext, "audio/mpeg")
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
    size_mb = len(audio_b64) / (1024 * 1024)
    if size_mb > MAX_AUDIO_SIZE_MB:
        raise ValueError(f"音频片段 Base64 编码后 {size_mb:.1f}MB，超过上限 {MAX_AUDIO_SIZE_MB}MB")
    return f"data:{mime};base64,{audio_b64}"


def _transcribe_chunk(chunk_path: str, language: str, idx: int) -> tuple[int, str, str]:
    """转写单个音频片段，返回 (index, text, error)"""
    try:
        data_url = _read_audio_as_data_url(chunk_path)
        client = OpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)
        completion = client.chat.completions.create(
            model=MIMO_ASR_MODEL,
            messages=[{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data_url}}]}],
            extra_body={"asr_options": {"language": language}},
        )
        text = completion.choices[0].message.content if completion.choices else ""
        return (idx, text, "")
    except Exception as e:
        return (idx, "", str(e))


def transcribe(audio_path: str, language: str = "auto") -> dict:
    """调用 MiMo ASR API 转写音频。
    长音频自动检测静音并分割，多段并行请求后合并结果。
    """
    if not MIMO_API_KEY:
        raise RuntimeError("未配置 MIMO_API_KEY 环境变量")

    duration = _get_audio_duration(audio_path)

    # 短音频直接转写，不分割
    if duration <= MIN_CHUNK_SEC:
        data_url = _read_audio_as_data_url(audio_path)
        client = OpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)
        completion = client.chat.completions.create(
            model=MIMO_ASR_MODEL,
            messages=[{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data_url}}]}],
            extra_body={"asr_options": {"language": language}},
        )
        text = completion.choices[0].message.content if completion.choices else ""
        return {"text": text, "language": language, "model": MIMO_ASR_MODEL, "error": None, "chunks": 1}

    # 长音频：检测静音 → 分割 → 并行识别 → 合并
    silence_points = _detect_silence_positions(audio_path)
    chunks = _compute_chunk_boundaries(duration, silence_points)

    # 如果只有 1 段，直接转写
    if len(chunks) <= 1:
        data_url = _read_audio_as_data_url(audio_path)
        client = OpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)
        completion = client.chat.completions.create(
            model=MIMO_ASR_MODEL,
            messages=[{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data_url}}]}],
            extra_body={"asr_options": {"language": language}},
        )
        text = completion.choices[0].message.content if completion.choices else ""
        return {"text": text, "language": language, "model": MIMO_ASR_MODEL, "error": None, "chunks": 1}

    # 提取所有片段
    chunk_dir = tempfile.mkdtemp(prefix="asr_chunks_")
    try:
        chunk_paths = []
        for i, (start, end) in enumerate(chunks):
            cp = _extract_chunk(audio_path, start, end, chunk_dir, i)
            chunk_paths.append((i, cp, start, end))

        # 并行转写
        results = {}
        errors = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(_transcribe_chunk, cp, language, i): i for i, cp, _, _ in chunk_paths}
            for future in as_completed(futures):
                idx, text, err = future.result()
                results[idx] = text
                if err:
                    errors.append(f"[chunk {idx}] {err}")

        # 按顺序合并文本
        merged = "\n\n".join(results[i] for i in sorted(results.keys()) if results[i])

        error_msg = "; ".join(errors) if errors else None
        if error_msg and not merged:
            return {"text": "", "language": language, "model": MIMO_ASR_MODEL, "error": error_msg, "chunks": len(chunks)}

        return {"text": merged, "language": language, "model": MIMO_ASR_MODEL, "error": error_msg, "chunks": len(chunks)}
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)
