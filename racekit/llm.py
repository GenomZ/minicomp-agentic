"""Talk to a language model. One function: ask().

    from racekit import llm
    text = llm.ask("ollama:llama3.1:8b", system="You are a race engineer.", prompt="Say hi.")

The model name starts with the provider:

    "ollama:llama3.1:8b"            a model on your own laptop (Ollama)
    "lmstudio:<model name>"         a model on your own laptop (LM Studio)
    "minimax:MiniMax-M3"            MiniMax, needs MINIMAX_API_KEY in the file .env
    "anthropic:claude-haiku-5-5"    Claude, needs ANTHROPIC_API_KEY in the file .env
    "openai:<model name>"           OpenAI, needs OPENAI_API_KEY in the file .env

Keys go into a file called .env next to README.md (copy .env.example). Never into a notebook.
"""

import json
import os
import re
import time
from pathlib import Path

# provider -> where it lives, which key it needs, and whether it accepts a temperature
PROVIDERS = {
    "ollama":   {"url": "http://localhost:11434/v1", "key": None, "temperature": True},
    "lmstudio": {"url": "http://localhost:1234/v1", "key": None, "temperature": True},
    "minimax":  {"url": "https://api.minimax.io/v1", "key": "MINIMAX_API_KEY", "temperature": False},
    "openai":   {"url": None, "key": "OPENAI_API_KEY", "temperature": False},
}

STATS = {"calls": 0, "seconds": 0.0}      # how many calls we made and how long we waited
_clients = {}


class ModelError(Exception):
    """The model could not be reached or did not answer."""


def ask(model, system, prompt, temperature=0.2, thinking=False, max_tokens=700, json_only=False):
    """Send one question, get the answer as text."""
    provider, _, name = model.partition(":")
    started = time.time()
    try:
        if provider == "anthropic":
            text = _ask_anthropic(name, system, prompt, thinking, max_tokens)
        elif provider in PROVIDERS:
            text = _ask_openai_style(provider, name, system, prompt, temperature, thinking, max_tokens, json_only)
        else:
            raise ModelError(f"unknown provider {provider!r}: use one of {', '.join(PROVIDERS)}, anthropic")
    except ModelError:
        raise
    except Exception as error:
        raise ModelError(f"{model}: {type(error).__name__}: {str(error)[:200]}") from error
    STATS["calls"] += 1
    STATS["seconds"] += time.time() - started
    return text


def ask_json(model, system, prompt, **options):
    """Like ask(), but the answer is read as a JSON object (a dict). Returns (dict, raw text)."""
    text = ask(model, system, prompt, json_only=True, **options)
    return read_json(text), text


def read_json(text):
    """Find the first {...} in the answer. Models like to wrap JSON in words; we do not mind."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start = text.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                try:
                    found = json.loads(text[start:end + 1])
                    if isinstance(found, dict):
                        return found
                except json.JSONDecodeError:
                    pass
                break
        start = text.find("{", start + 1)
    raise ModelError(f"no JSON in the answer: {text[:120]!r}")


# ---------------------------------------------------------------------- providers
def _ask_openai_style(provider, name, system, prompt, temperature, thinking, max_tokens, json_only):
    """Ollama, LM Studio, MiniMax and OpenAI all speak the same protocol."""
    from openai import OpenAI
    info = PROVIDERS[provider]
    if provider not in _clients:
        key = os.environ.get(info["key"], "") if info["key"] else "not-needed"
        if not key:
            raise ModelError(f"{info['key']} is not set: put it into the file .env")
        _clients[provider] = OpenAI(base_url=info["url"], api_key=key, timeout=120, max_retries=1)

    options = {"max_tokens": max_tokens * (6 if thinking else 1)}
    if info["temperature"]:
        options["temperature"] = temperature
    if provider == "ollama":
        options["reasoning_effort"] = "medium" if thinking else "none"       # qwen3 and friends: think or not
        if json_only:
            options["response_format"] = {"type": "json_object"}             # Ollama can force pure JSON: faster
    if provider == "minimax":
        extra = {"reasoning_split": True}                                    # keep thinking out of the answer
        if not thinking:
            extra["thinking"] = {"type": "disabled"}
        options["extra_body"] = extra

    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    try:
        reply = _clients[provider].chat.completions.create(model=name, messages=messages, **options)
    except Exception as error:
        if provider == "ollama" and "reasoning_effort" in options and "think" in str(error).lower():
            del options["reasoning_effort"]                                  # this model cannot think: ask plainly
            reply = _clients[provider].chat.completions.create(model=name, messages=messages, **options)
        else:
            raise
    if not reply.choices:
        raise ModelError(f"{provider}:{name} sent an empty reply")
    return reply.choices[0].message.content or ""


def _ask_anthropic(name, system, prompt, thinking, max_tokens):
    import anthropic
    if "anthropic" not in _clients:
        _clients["anthropic"] = anthropic.Anthropic(timeout=120, max_retries=1)   # reads ANTHROPIC_API_KEY
    options = {"output_config": {"effort": "medium" if thinking else "low"}}
    if "haiku" in name and not thinking:
        options["thinking"] = {"type": "disabled"}       # Haiku may skip thinking: the fastest answers
    reply = _clients["anthropic"].messages.create(
        model=name, system=system, messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens * (6 if thinking else 2), **options)
    if reply.stop_reason == "refusal":
        raise ModelError(f"anthropic:{name} declined to answer")
    return "".join(block.text for block in reply.content if block.type == "text")


def check(model):
    """Is the model there? Prints one line and returns True or False."""
    if model == "fake":
        print("fake: no model needed, the built-in rule brain answers")
        return True
    started = time.time()
    try:
        answer = ask(model, "Answer in one word.", "Say: ready", max_tokens=200)
    except ModelError as error:
        print(f"NOT READY  {error}")
        return False
    print(f"READY  {model} answered {answer.strip()[:30]!r} in {time.time() - started:.1f} s")
    return True


# ---------------------------------------------------------------------- the .env file
def _load_env():
    """Read KEY=value lines from .env in the project folder into the environment."""
    for folder in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent.parent]:
        env = folder / ".env"
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition("=")
                if key.strip() and not key.strip().startswith("#") and value.strip():
                    os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
            return


_load_env()
