import json
import re
from typing import Any, TypeVar
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def extract_json_object(raw_text: str) -> str:
    """Strip markdown code fences and isolate the outermost JSON object."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


async def call_json_with_retry(
    client: Any,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[T],
    max_retries: int = 2,
) -> tuple[T, int]:
    """Call Chat Completions JSON mode and auto-repair malformed JSON up to max_retries."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    total_tokens = 0
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        response = await client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=messages,
        )
        usage = getattr(response, "usage", None)
        if usage and getattr(usage, "total_tokens", None):
            total_tokens += int(usage.total_tokens)

        raw = response.choices[0].message.content or "{}"
        candidate = extract_json_object(raw)
        try:
            parsed = json.loads(candidate, strict=False)
            if not isinstance(parsed, dict):
                raise ValueError("JSON root must be an object")
            return schema_cls.model_validate(parsed), total_tokens
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    f"你刚才输出的 JSON 解析失败（错误：{exc}）。"
                    "请检查字符串内部的英文双引号是否未转义（可改用中文引号或单引号），"
                    "重新只输出一份严格合法的 JSON 对象。"
                ),
            })

    raise ValueError(f"连续 {max_retries + 1} 次解析 JSON 失败: {last_error}")
