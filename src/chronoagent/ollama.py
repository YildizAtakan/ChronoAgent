"""Local Ollama client for schema-constrained responses."""

import json
from http.client import HTTPException, IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    pass


def complete_chat_message(payload: object) -> bool:
    """Recognize a complete non-streaming chat envelope, independently of model output formatting."""
    return (isinstance(payload, dict) and "error" not in payload and payload.get("done", True) is True
            and isinstance(payload.get("message"), dict) and isinstance(payload["message"].get("content"), str))


DEFAULT_CHAT_TIMEOUT = 180
DEFAULT_MODEL = "gemma4:12b-it-qat"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def positive_seconds(value: str) -> int:
    seconds = int(value)
    if seconds <= 0:
        raise ValueError("timeout must be a positive number of seconds")
    return seconds


def _read_chat(request: Request, usage: list[dict] | None, timeout: int) -> dict:
    for attempt in range(2):
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            if isinstance(payload, dict) and "error" in payload:
                raise OllamaError(f"Ollama reported an error: {payload['error']}")
            if complete_chat_message(payload):
                return payload
            failure = "Ollama returned an incomplete chat response."
        except HTTPError as exc:
            with exc:
                try:
                    detail = exc.read().decode(errors="replace")
                except IncompleteRead as interrupted:
                    detail = interrupted.partial.decode(errors="replace") + " (incomplete error response)"
                except (HTTPException, OSError) as interrupted:
                    detail = f"Could not read the error response: {interrupted}"
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except (OSError, HTTPException) as exc:
            cause = exc.reason if isinstance(exc, URLError) else exc
            if isinstance(cause, TimeoutError):
                if usage is not None:
                    usage.append({"prompt_tokens": None, "generated_tokens": None, "done_reason": "timeout"})
                raise OllamaError(f"Ollama chat request timed out (socket timeout {timeout}s) at {request.full_url}.") from exc
            disconnected = isinstance(cause, (ConnectionResetError, IncompleteRead, BrokenPipeError))
            if disconnected and usage is not None:
                usage.append({"prompt_tokens": None, "generated_tokens": None, "done_reason": "disconnected"})
            if not disconnected or attempt:
                raise OllamaError(f"Could not complete a request to Ollama at {request.full_url}: {exc}") from exc
            continue
        except ValueError:
            failure = "Ollama returned an invalid JSON response."
        if usage is not None:
            usage.append({"prompt_tokens": None, "generated_tokens": None, "done_reason": "invalid_response"})
        if attempt:
            raise OllamaError(failure)
    raise OllamaError("Ollama request failed after retries.")


class Ollama:
    def __init__(self, model: str, url: str = DEFAULT_OLLAMA_URL, *,
                 timeout: int = DEFAULT_CHAT_TIMEOUT, think: bool = False,
                 num_ctx: int = 2048, seed: int = 13, output_tokens: int | None = None,
                 keep_alive: str = "10m") -> None:
        if not model or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not url or not url.strip():
            raise ValueError("url must be a non-empty string")
        if type(timeout) is not int or timeout <= 0:
            raise ValueError("timeout must be a positive integer in seconds")
        if type(num_ctx) is not int or num_ctx <= 0:
            raise ValueError("num_ctx must be a positive integer")
        if output_tokens is not None and (type(output_tokens) is not int or output_tokens <= 0):
            raise ValueError("output_tokens must be a positive integer")
        self.timeout = timeout
        self.model = model.strip()
        self.url = url.strip().rstrip("/")
        self.think = think
        self.num_ctx = num_ctx
        self.seed = seed
        self.keep_alive = keep_alive
        self.output_tokens = output_tokens if output_tokens is not None else (1024 if think else 192)

    def __call__(
        self, messages: list[dict[str, str]], schema: dict, *, usage: list[dict] | None = None,
    ) -> object:
        for budget in (self.output_tokens, 2 * self.output_tokens):
            request = Request(
                f"{self.url}/api/chat",
                data=json.dumps({
                    "model": self.model,
                    "messages": messages,
                    "format": schema,
                    "stream": False,
                    "think": self.think,
                    "keep_alive": self.keep_alive,
                    "options": {"temperature": 0, "seed": self.seed, "num_ctx": self.num_ctx, "num_predict": budget},
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            payload = _read_chat(request, usage, self.timeout)
            if usage is not None:
                counts = {}
                for name, field in (("prompt_tokens", "prompt_eval_count"), ("generated_tokens", "eval_count")):
                    value = payload.get(field)
                    counts[name] = value if type(value) is int and value >= 0 else None
                usage.append({**counts, "done_reason": payload.get("done_reason")})
            try:
                return json.loads(payload["message"]["content"])
            except ValueError:
                if payload.get("done_reason") != "length" or budget != self.output_tokens:
                    return None
                if usage is not None:
                    usage[-1]["retry_with_output_tokens"] = 2 * budget
        return None
