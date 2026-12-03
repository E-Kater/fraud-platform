"""OpenAI-совместимый клиент локального vLLM."""

import os


class LLMUnavailableError(RuntimeError):
    """Модель не вернула доступный ответ."""


def base_url() -> str:
    port = os.getenv("VLLM_PORT", "8001")
    return os.getenv("VLLM_BASE_URL", f"http://localhost:{port}/v1").rstrip("/")


def model_name() -> str:
    return os.getenv("VLLM_MODEL", "qwen-fraud")


async def generate(prompt: str, max_tokens: int = 200, temperature: float = 0.1) -> str:
    try:
        from openai import APIError, AsyncOpenAI
    except ImportError as exc:
        raise LLMUnavailableError("Установите extra llm") from exc

    try:
        async with AsyncOpenAI(
            base_url=base_url(),
            api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
            timeout=10,
            max_retries=0,
        ) as client:
            response = await client.chat.completions.create(
                model=model_name(),
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Объясни оценку риска по предоставленным данным. "
                            "Пиши по-русски, кратко. Не определяй факт мошенничества, "
                            "не рекомендуй санкции и не добавляй исходные данные."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
    except APIError as exc:
        raise LLMUnavailableError("vLLM недоступен") from exc

    message = response.choices[0].message.content if response.choices else None
    if not message or not message.strip():
        raise LLMUnavailableError("vLLM вернул пустой ответ")
    return message.strip()
