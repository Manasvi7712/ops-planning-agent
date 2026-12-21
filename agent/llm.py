"""Model access. Any OpenAI-compatible endpoint works; the default is local Ollama."""

import os

from openai import OpenAI

PROVIDERS = {
    "ollama": ("http://localhost:11434/v1", None, "llama3.2"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", None),
}


class LLM:
    def __init__(self, provider=None, model=None):
        self.provider = provider or os.environ.get("PROVIDER", "ollama")
        if self.provider not in PROVIDERS:
            raise ValueError(f"unknown PROVIDER '{self.provider}': use {', '.join(PROVIDERS)}")
        url, key_env, default = PROVIDERS[self.provider]
        self.model = model or os.environ.get("MODEL") or default
        if not self.model:
            raise ValueError(f"set MODEL for provider '{self.provider}'")
        key = os.environ.get(key_env) if key_env else "local"
        if not key:
            raise ValueError(f"set {key_env} to use provider '{self.provider}'")
        self.client = OpenAI(base_url=os.environ.get("LLM_BASE_URL", url), api_key=key, timeout=90)

    def __call__(self, messages, tools=None):
        extra = {"tools": tools} if tools else {}
        if os.environ.get("REASONING_EFFORT"):  # "none" turns off thinking in Qwen3
            extra["reasoning_effort"] = os.environ["REASONING_EFFORT"]
        reply = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0, seed=0, max_tokens=1500, **extra)
        return reply.choices[0].message, reply.usage
