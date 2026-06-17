# 语音识别与管理平台 — 架构设计文档

## 1. 概述

基于小爱 MiMo-V2.5-ASR 语音识别 API 和 DeepSeek 大语言模型，构建一个 Web 应用，支持：
- 音频上传与批量管理
- 语音转文字（ASR）
- 内容智能整理与摘要生成
- 标签自动生成与管理
- 重要事项自动识别
- 全局搜索与筛选

## 2. 技术栈

| 层面 | 技术 | 说明 |
|------|------|------|
| 后端框架 | Python FastAPI + uvicorn | 高性能异步 Web 框架 |
| ASR 引擎 | 小爱 MiMo-V2.5-ASR | OpenAI 兼容接口 |
| 文本 LLM | DeepSeek (deepseek-chat) | OpenAI 兼容接口，用于整理/摘要/标签/重要事项 |
| 前端 | 单页 HTML + Vanilla JS + Tailwind CSS CDN | 零构建依赖，直接可用 |
| 存储 | JSON 文件系统 | 音频文件 + JSON 数据记录 |

## 3. 数据模型

每一条录音为一个 JSON 文件，存储在 `data/recordings/{id}.json`：

```json
{
  "id": "uuid",
  "filename": "meeting_20260616.wav",
  "audio_path": "data/audio/{id}.wav",
  "created_at": "2026-06-16T14:00:00Z",
  "updated_at": "2026-06-16T14:05:30Z",
  "status": "completed",
  "language": "zh",
  "tags": ["会议", "项目A"],
  "asr_result": {
    "text": "完整的转写文本...",
    "language": "zh",
    "segments": [],
    "error": null,
    "model": "mimo-v2.5-asr",
    "processed_at": "2026-06-16T14:02:00Z"
  },
  "organized_content": {
    "title": "内容标题",
    "sections": [
      {"heading": "议题一", "content": "..."}
    ],
    "key_points": ["要点1", "要点2"],
    "important_items": [
      {"type": "deadline", "description": "截止日期描述", "priority": "high"}
    ],
    "action_items": ["待办1", "待办2"],
    "processed_at": "2026-06-16T14:04:00Z"
  },
  "summary": {
    "short": "一句话摘要",
    "detailed": "详细摘要内容...",
    "processed_at": "2026-06-16T14:05:00Z"
  },
  "metadata": {
    "duration_seconds": 120.5,
    "file_size_bytes": 1024000,
    "format": "wav"
  }
}
```

### 状态机

```
uploaded → transcribing → transcribed → organizing → organized → summarizing → completed
                                                                                    ↓
                                                        (任意状态) → error
```

每个处理步骤可独立重新执行（重新识别/重新整理/重新摘要），重置对应字段并更新状态。

## 4. API 设计

### 4.1 音频上传
```
POST /api/upload
Content-Type: multipart/form-data
Body: file (audio/wav or audio/mpeg)
Response: { id, filename, status, created_at }
```

### 4.2 语音识别
```
POST /api/recordings/{id}/transcribe
Body: { language?: "zh"|"en"|"auto" }
Response: { id, status, asr_result }
```

### 4.3 内容整理
```
POST /api/recordings/{id}/organize
Response: { id, status, organized_content }
```
调用 DeepSeek 对转写文本进行结构化整理：
- 提取标题
- 划分章节
- 提取关键要点
- 识别重要事项（截止日期、决策、风险等）
- 生成待办事项
- 生成标签

### 4.4 摘要生成
```
POST /api/recordings/{id}/summarize
Response: { id, status, summary }
```
调用 DeepSeek 生成一句话摘要和详细摘要。

### 4.5 录音列表
```
GET /api/recordings?status=&tags=&sort_by=&order=
Response: { total, items: [...] }
```
支持按状态、标签筛选，按时间排序。

### 4.6 获取单条录音
```
GET /api/recordings/{id}
Response: { ...full recording object }
```

### 4.7 删除录音
```
DELETE /api/recordings/{id}
Response: { success: true }
```

### 4.8 更新标签
```
PUT /api/recordings/{id}/tags
Body: { tags: ["tag1", "tag2"] }
Response: { id, tags }
```

### 4.9 全局搜索
```
GET /api/search?q=keyword&scope=all|asr_text|summary|tags
Response: { total, items: [...] }
```

### 4.10 获取所有标签
```
GET /api/tags
Response: { tags: ["标签1", "标签2", ...], counts: {...} }
```

## 5. 目录结构

```
voice2text/
├── backend/
│   ├── app.py            # FastAPI 主应用 + 路由
│   ├── config.py         # 配置（API Key、路径等）
│   ├── asr_service.py    # MiMo ASR 服务封装
│   ├── llm_service.py    # DeepSeek LLM 服务封装
│   ├── storage.py        # JSON 文件存储引擎
│   └── requirements.txt  # 依赖
├── frontend/
│   └── index.html        # SPA 前端
├── data/
│   ├── audio/            # 上传的音频文件
│   └── recordings/       # JSON 数据文件
└── ARCHITECTURE.md       # 本文档
```

## 6. 前端页面设计

### 布局：左侧列表 + 右侧详情（桌面端两栏，移动端堆叠）

### 功能区域：
1. **顶部工具栏**：全局搜索框、上传按钮
2. **左侧面板**：录音列表（支持标签筛选、状态筛选、排序）
3. **右侧面板**：详情视图，包含：
   - 基本信息（文件名、时长、日期、标签）
   - 操作按钮（重新识别、重新整理、重新摘要）
   - Tab 切换：原始转写 / 整理内容 / 摘要
   - 重要事项高亮卡片
   - 标签管理（添加/删除）

## 7. 环境变量配置

```bash
MIMO_API_KEY=your_mimo_api_key      # 小爱 MiMo API 密钥
DEEPSEEK_API_KEY=your_deepseek_key   # DeepSeek API 密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1  # DeepSeek 端点
MIMO_BASE_URL=https://api.xiaomimimo.com/v1     # MiMo 端点
DATA_DIR=./data                      # 数据存储目录
```
