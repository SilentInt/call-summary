"""FastAPI 主应用 — 定义所有 REST API 路由"""

import os
import subprocess
import threading
from datetime import datetime, timezone
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .storage import Storage
from .asr_service import transcribe, convert_to_wav
from .llm_service import organize_text, summarize_text, generate_tags
from .config import SUPPORTED_MIME_TYPES, SUPPORTED_LANGUAGES, DATA_DIR, NEEDS_CONVERSION

storage = Storage()

# 处理锁：防止同一录音被同时发起多个相同操作
_processing_locks: dict[str, threading.Lock] = {}
_locks_lock = threading.Lock()

PROCESSING_STATES = {"transcribing", "organizing", "summarizing"}


def _acquire_lock(recording_id: str, operation: str) -> bool:
    """尝试获取处理锁，返回是否成功"""
    key = f"{recording_id}:{operation}"
    with _locks_lock:
        if key in _processing_locks:
            return False
        _processing_locks[key] = threading.Lock()
    _processing_locks[key].acquire()
    return True


def _release_lock(recording_id: str, operation: str):
    """释放处理锁"""
    key = f"{recording_id}:{operation}"
    with _locks_lock:
        lock = _processing_locks.pop(key, None)
    if lock:
        lock.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(title="Voice2Text", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
app.mount("/audio", StaticFiles(directory=os.path.join(DATA_DIR, "audio")), name="audio")


# ── Request/Response Models ──

class TranscribeRequest(BaseModel):
    language: str = "auto"

class TagsUpdateRequest(BaseModel):
    tags: list[str]


# ── API Routes ──

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "文件名为空")

    content_type = file.content_type or ""
    ext = SUPPORTED_MIME_TYPES.get(content_type)
    if not ext:
        ext = os.path.splitext(file.filename)[1].lstrip(".").lower()
    if ext not in SUPPORTED_MIME_TYPES.values():
        raise HTTPException(400, f"不支持的音频格式: {ext}")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(400, "文件为空")

    needs_convert = ext in NEEDS_CONVERSION
    save_ext = "wav" if needs_convert else ext
    recording_id, audio_path = storage.save_audio(file_bytes, save_ext)

    if needs_convert:
        try:
            convert_to_wav(audio_path)
        except subprocess.CalledProcessError as e:
            raise HTTPException(400, f"音频转换失败: {e.stderr.decode()}")

    record = storage.create_recording(
        recording_id=recording_id,
        filename=file.filename,
        audio_path=audio_path,
        file_size=len(file_bytes),
        fmt=save_ext
    )

    return {
        "id": record["id"],
        "filename": record["filename"],
        "status": record["status"],
        "created_at": record["created_at"]
    }


@app.post("/api/recordings/{recording_id}/transcribe")
def transcribe_recording(recording_id: str, req: TranscribeRequest = None):
    if req is None:
        req = TranscribeRequest()

    if req.language not in SUPPORTED_LANGUAGES:
        raise HTTPException(400, f"不支持的语言: {req.language}")

    record = storage.get(recording_id)
    if not record:
        raise HTTPException(404, "录音不存在")
    if record["status"] in PROCESSING_STATES:
        raise HTTPException(409, f"录音正在 {record['status']} 处理中，请等待完成后再试")

    if not os.path.exists(record["audio_path"]):
        raise HTTPException(404, "音频文件不存在")

    if not _acquire_lock(recording_id, "transcribe"):
        raise HTTPException(409, "该录音正在进行语音识别，请勿重复操作")

    try:
        record["status"] = "transcribing"
        record["language"] = req.language
        storage.save(recording_id, record)

        result = transcribe(record["audio_path"], req.language)
        result["processed_at"] = datetime.now(timezone.utc).isoformat()
        record["asr_result"] = result
        record["status"] = "transcribed"
    except Exception as e:
        record["asr_result"] = {"text": "", "language": req.language, "model": "", "error": str(e), "processed_at": None}
        record["status"] = "error"
        storage.save(recording_id, record)
        raise HTTPException(500, f"语音识别失败: {str(e)}")
    finally:
        _release_lock(recording_id, "transcribe")

    storage.save(recording_id, record)
    return {"id": record["id"], "status": record["status"], "asr_result": record["asr_result"]}


@app.post("/api/recordings/{recording_id}/organize")
def organize_recording(recording_id: str):
    record = storage.get(recording_id)
    if not record:
        raise HTTPException(404, "录音不存在")
    if record["status"] in PROCESSING_STATES:
        raise HTTPException(409, f"录音正在 {record['status']} 处理中，请等待完成后再试")
    if not record.get("asr_result") or not record["asr_result"].get("text"):
        raise HTTPException(400, "请先完成语音识别")

    if not _acquire_lock(recording_id, "organize"):
        raise HTTPException(409, "该录音正在进行内容整理，请勿重复操作")

    try:
        record["status"] = "organizing"
        storage.save(recording_id, record)

        asr_text = record["asr_result"]["text"]
        org = organize_text(asr_text)
        org["processed_at"] = datetime.now(timezone.utc).isoformat()
        record["organized_content"] = org
        record["status"] = "organized"

        auto_tags = org.get("tags", [])
        if auto_tags:
            existing = set(record.get("tags", []))
            for t in auto_tags:
                if t not in existing:
                    existing.add(t)
            record["tags"] = list(existing)
    except Exception as e:
        record["status"] = "error"
        storage.save(recording_id, record)
        raise HTTPException(500, f"内容整理失败: {str(e)}")
    finally:
        _release_lock(recording_id, "organize")

    storage.save(recording_id, record)
    return {"id": record["id"], "status": record["status"], "organized_content": record["organized_content"]}


@app.post("/api/recordings/{recording_id}/summarize")
def summarize_recording(recording_id: str):
    record = storage.get(recording_id)
    if not record:
        raise HTTPException(404, "录音不存在")
    if record["status"] in PROCESSING_STATES:
        raise HTTPException(409, f"录音正在 {record['status']} 处理中，请等待完成后再试")
    if not record.get("asr_result") or not record["asr_result"].get("text"):
        raise HTTPException(400, "请先完成语音识别")

    if not _acquire_lock(recording_id, "summarize"):
        raise HTTPException(409, "该录音正在进行摘要生成，请勿重复操作")

    try:
        record["status"] = "summarizing"
        storage.save(recording_id, record)

        summary = summarize_text(
            record["asr_result"]["text"],
            record.get("organized_content")
        )
        summary["processed_at"] = datetime.now(timezone.utc).isoformat()
        record["summary"] = summary
        record["status"] = "completed"
    except Exception as e:
        record["status"] = "error"
        storage.save(recording_id, record)
        raise HTTPException(500, f"摘要生成失败: {str(e)}")
    finally:
        _release_lock(recording_id, "summarize")

    storage.save(recording_id, record)
    return {"id": record["id"], "status": record["status"], "summary": record["summary"]}


@app.post("/api/recordings/{recording_id}/auto-tags")
def auto_tag_recording(recording_id: str):
    record = storage.get(recording_id)
    if not record:
        raise HTTPException(404, "录音不存在")
    if record["status"] in PROCESSING_STATES:
        raise HTTPException(409, f"录音正在 {record['status']} 处理中，请等待完成后再试")
    if not record.get("asr_result") or not record["asr_result"].get("text"):
        raise HTTPException(400, "请先完成语音识别")

    try:
        new_tags = generate_tags(record["asr_result"]["text"], record.get("tags", []))
        existing = set(record.get("tags", []))
        for t in new_tags:
            existing.add(t)
        record["tags"] = list(existing)
    except Exception as e:
        raise HTTPException(500, f"标签生成失败: {str(e)}")

    storage.save(recording_id, record)
    return {"id": record["id"], "tags": record["tags"]}


@app.get("/api/recordings")
def list_recordings(
    status: str = Query(None),
    tags: str = Query(None),
    sort_by: str = Query("created_at"),
    order: str = Query("desc"),
):
    tag_list = tags.split(",") if tags else None
    items = storage.list_all(status=status, tags=tag_list, sort_by=sort_by, order=order)
    return {"total": len(items), "items": items}


@app.get("/api/recordings/{recording_id}")
def get_recording(recording_id: str):
    record = storage.get(recording_id)
    if not record:
        raise HTTPException(404, "录音不存在")
    return record


@app.delete("/api/recordings/{recording_id}")
def delete_recording(recording_id: str):
    ok = storage.delete(recording_id)
    if not ok:
        raise HTTPException(404, "录音不存在")
    return {"success": True}


@app.put("/api/recordings/{recording_id}/tags")
def update_tags(recording_id: str, req: TagsUpdateRequest):
    record = storage.get(recording_id)
    if not record:
        raise HTTPException(404, "录音不存在")
    record["tags"] = list({t.strip() for t in req.tags if t.strip()})
    storage.save(recording_id, record)
    return {"id": record["id"], "tags": record["tags"]}


@app.get("/api/search")
def search_recordings(
    q: str = Query(..., min_length=1),
    scope: str = Query("all"),
):
    if scope not in ("all", "asr_text", "summary", "tags"):
        raise HTTPException(400, "scope 参数无效")
    results = storage.search(q, scope)
    return {"total": len(results), "items": results}


@app.get("/api/tags")
def get_all_tags():
    return storage.get_all_tags()


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(frontend_dir, "index.html"))


if __name__ == "__main__":
    import uvicorn
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8080, reload=True)
