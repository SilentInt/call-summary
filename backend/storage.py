"""JSON 文件存储引擎 — 实现录音数据的 CRUD 操作"""

import json
import os
import uuid
import shutil
from datetime import datetime, timezone
from typing import Optional

from .config import DATA_DIR


class Storage:
    def __init__(self):
        self.audio_dir = os.path.join(DATA_DIR, "audio")
        self.recordings_dir = os.path.join(DATA_DIR, "recordings")
        os.makedirs(self.audio_dir, exist_ok=True)
        os.makedirs(self.recordings_dir, exist_ok=True)

    def _path(self, recording_id: str) -> str:
        return os.path.join(self.recordings_dir, f"{recording_id}.json")

    def save_audio(self, file_bytes: bytes, file_ext: str) -> tuple[str, str]:
        """保存音频文件，返回 (recording_id, audio_path)"""
        rid = uuid.uuid4().hex[:12]
        filename = f"{rid}.{file_ext}"
        path = os.path.join(self.audio_dir, filename)
        with open(path, "wb") as f:
            f.write(file_bytes)
        return rid, path

    def create_recording(self, recording_id: str, filename: str, audio_path: str,
                         file_size: int, fmt: str) -> dict:
        """创建录音 JSON 记录"""
        now = datetime.now(timezone.utc).isoformat()
        record = {
            "id": recording_id,
            "filename": filename,
            "audio_path": audio_path,
            "created_at": now,
            "updated_at": now,
            "status": "uploaded",
            "language": "auto",
            "tags": [],
            "asr_result": None,
            "organized_content": None,
            "summary": None,
            "metadata": {
                "duration_seconds": None,
                "file_size_bytes": file_size,
                "format": fmt
            }
        }
        self.save(recording_id, record)
        return record

    def save(self, recording_id: str, record: dict):
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(self._path(recording_id), "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

    def get(self, recording_id: str) -> Optional[dict]:
        path = self._path(recording_id)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_all(self, status: Optional[str] = None, tags: Optional[list] = None,
                 sort_by: str = "created_at", order: str = "desc") -> list:
        records = []
        for fname in os.listdir(self.recordings_dir):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(self.recordings_dir, fname), "r", encoding="utf-8") as f:
                rec = json.load(f)
                records.append(rec)

        if status:
            records = [r for r in records if r.get("status") == status]
        if tags:
            tag_set = set(tags)
            records = [r for r in records if tag_set & set(r.get("tags", []))]

        reverse = order == "desc"
        records.sort(key=lambda r: r.get(sort_by, ""), reverse=reverse)
        return records

    def delete(self, recording_id: str) -> bool:
        record = self.get(recording_id)
        if not record:
            return False
        # 删除音频文件
        audio_path = record.get("audio_path", "")
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)
        # 删除 JSON 记录
        os.remove(self._path(recording_id))
        return True

    def get_all_tags(self) -> dict:
        """获取所有标签及其出现次数"""
        counts = {}
        for fname in os.listdir(self.recordings_dir):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(self.recordings_dir, fname), "r", encoding="utf-8") as f:
                rec = json.load(f)
                for tag in rec.get("tags", []):
                    counts[tag] = counts.get(tag, 0) + 1
        sorted_tags = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        return {"tags": [t for t, _ in sorted_tags], "counts": dict(sorted_tags)}

    def search(self, keyword: str, scope: str = "all") -> list:
        """全局搜索"""
        results = []
        kw = keyword.lower()
        for fname in os.listdir(self.recordings_dir):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(self.recordings_dir, fname), "r", encoding="utf-8") as f:
                rec = json.load(f)
                score = 0
                if scope in ("all", "asr_text"):
                    asr_text = rec.get("asr_result", {}) or {}
                    if kw in asr_text.get("text", "").lower():
                        score += 10
                if scope in ("all", "summary"):
                    summary = rec.get("summary", {}) or {}
                    if kw in summary.get("short", "").lower():
                        score += 5
                    if kw in summary.get("detailed", "").lower():
                        score += 5
                if scope in ("all", "tags"):
                    if any(kw in t.lower() for t in rec.get("tags", [])):
                        score += 8
                if kw in rec.get("filename", "").lower():
                    score += 3
                if rec.get("organized_content"):
                    org = rec["organized_content"]
                    if kw in org.get("title", "").lower():
                        score += 4
                    for item in org.get("key_points", []):
                        if kw in item.lower():
                            score += 3
                if score > 0:
                    results.append({"recording": rec, "score": score})
        results.sort(key=lambda r: r["score"], reverse=True)
        return results
