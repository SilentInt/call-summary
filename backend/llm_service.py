"""LLM 服务 — 封装文本整理、摘要、标签生成等调用（deepseek-v4-flash）"""

import json
import re
from openai import OpenAI

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


def _get_client():
    if not LLM_API_KEY:
        raise RuntimeError("未配置 LLM_API_KEY 环境变量")
    return OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)


def _chat(system_prompt: str, user_message: str, temperature: float = 0.3) -> str:
    client = _get_client()
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""


def organize_text(asr_text: str) -> dict:
    """对转写文本进行结构化整理"""
    system_prompt = """你是一个专业的会议记录整理助手。请对以下语音转写文本进行结构化整理。
要求：
1. 提取合适的标题
2. 将内容划分为逻辑章节（每个章节包含 heading 和 content）
3. 提取 3-8 个关键要点
4. 识别重要事项（截止日期、决策、风险、承诺等），每项标注类型和优先级(high/medium/low)
5. 提取待办事项列表
6. 为内容生成 3-6 个标签

请严格按照以下 JSON 格式返回，不要包含其他文字：
{
  "title": "标题",
  "sections": [{"heading": "章节标题", "content": "章节内容"}],
  "key_points": ["要点1", "要点2"],
  "important_items": [{"type": "deadline/decision/risk/commitment/other", "description": "描述", "priority": "high/medium/low"}],
  "action_items": ["待办1", "待办2"],
  "tags": ["标签1", "标签2"]
}"""

    result = _chat(system_prompt, asr_text)

    # 尝试提取 JSON
    try:
        # 处理可能的 markdown 代码块包裹
        json_match = re.search(r'\{[\s\S]*\}', result)
        if json_match:
            return json.loads(json_match.group())
    except json.JSONDecodeError:
        pass

    # 解析失败时返回原始内容
    return {
        "title": "",
        "sections": [{"heading": "原始转写", "content": asr_text}],
        "key_points": [],
        "important_items": [],
        "action_items": [],
        "tags": []
    }


def summarize_text(asr_text: str, organized_content: dict = None) -> dict:
    """生成摘要"""
    context = asr_text
    if organized_content and organized_content.get("title"):
        context = f"标题：{organized_content['title']}\n\n内容：\n{asr_text}"

    system_prompt = """你是一个专业的摘要生成助手。请为以下内容生成两种摘要：
1. short: 一句话摘要（不超过 50 字）
2. detailed: 详细摘要（200-400 字），包含关键信息和结论

请严格按照以下 JSON 格式返回，不要包含其他文字：
{
  "short": "一句话摘要",
  "detailed": "详细摘要内容"
}"""

    result = _chat(system_prompt, context)

    try:
        json_match = re.search(r'\{[\s\S]*\}', result)
        if json_match:
            return json.loads(json_match.group())
    except json.JSONDecodeError:
        pass

    return {"short": result[:100], "detailed": result}


def generate_tags(asr_text: str, existing_tags: list = None) -> list:
    """自动生成标签"""
    system_prompt = """请为以下文本内容生成 3-6 个简洁的标签（每个 2-5 字），标签应该能够概括内容的主题、场景或类型。
返回格式：["标签1", "标签2", "标签3"]
只返回 JSON 数组，不要包含其他文字。"""

    result = _chat(system_prompt, asr_text)

    try:
        json_match = re.search(r'\[[\s\S]*\]', result)
        if json_match:
            return json.loads(json_match.group())
    except json.JSONDecodeError:
        pass
    return []
