import os, requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

def _post_json(path, payload, timeout=120):
    url = f"{OLLAMA_URL}{path}"
    r = requests.post(url, json=payload, timeout=timeout)
    if r.status_code == 404 and path == "/api/generate":
        # older/newer server might expose /api/chat instead
        raise RuntimeError("ollama_generate_404")
    r.raise_for_status()
    return r.json()

def generate(prompt: str) -> str:
    # First try /api/generate (completion style)
    try:
        data = _post_json("/api/generate", {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_ctx": 2048,
                "low_vram": True
            }
        })
        return data.get("response", "")
    except RuntimeError as e:
        if str(e) != "ollama_generate_404":
            raise

    # Fallback to /api/chat (chat style)
    data = _post_json("/api/chat", {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful, factual assistant."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 2048,
            "low_vram": True
        }
    })
    # /api/chat returns {"message":{"role":"assistant","content":"..."}}
    msg = data.get("message", {}).get("content", "")
    return msg
