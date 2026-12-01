#!/usr/bin/env python3
import argparse
import json
import pathlib
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent


class EngineClient:
    def __init__(self, model_dir: str, shader_dir: str, max_ctx: int, draft_dir: str = "", spec_k: int = 4):
        self.tok = Tokenizer.from_file(str(pathlib.Path(model_dir) / "tokenizer.json"))
        cmd = [
            str(ROOT / "olmicro_vk"), "--model-dir", model_dir, "--shader-dir", shader_dir,
            "--max-ctx", str(max_ctx), "--serve-stdio",
        ]
        if draft_dir:
            cmd.extend(["--draft-dir", draft_dir, "--spec-k", str(spec_k)])
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"olmicro_vk failed to start cleanly (got {ready!r})")
        self.lock = threading.Lock()

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def generate(self, prompt: str, max_tokens: int, temperature: float, top_p: float, seed: int):
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        if not ids:
            ids = [100257]
        req = json.dumps({
            "tokens": ids,
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        })
        with self.lock:
            self.proc.stdin.write(req + "\n")
            self.proc.stdin.flush()
            resp_line = self.proc.stdout.readline()
        data = json.loads(resp_line)
        gen_ids = data["generated"]
        if gen_ids and gen_ids[-1] == 100257:
            gen_ids = gen_ids[:-1]
        text = self.tok.decode(gen_ids)
        return text, len(ids), len(data["generated"]), data


def make_handler(engine: EngineClient, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model_name, "backend": "olmicro_vk"})
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            max_tokens = int(body.get("max_tokens", 64))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 1.0))
            seed = int(body.get("seed", 0))

            if self.path == "/v1/completions":
                prompt = body.get("prompt", "")
                text, p_toks, c_toks, meta = engine.generate(prompt, max_tokens, temperature, top_p, seed)
                p_tps = round(p_toks / (meta["prefill_ms"] / 1000.0), 1) if meta["prefill_ms"] > 0 else 0.0
                self._send_json(200, {
                    "id": f"cmpl-{int(time.time())}",
                    "object": "text_completion",
                    "model": model_name,
                    "choices": [{"index": 0, "text": text, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks},
                    "timings": {
                        "prompt_per_second": p_tps,
                        "predicted_per_second": round(meta["tok_s"], 1),
                        "draft_n_accepted": meta.get("accepted", 0),
                        "draft_n": meta.get("drafted", 0),
                    },
                })
            elif self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                prompt = "\n".join(m.get("content", "") for m in msgs)
                text, p_toks, c_toks, meta = engine.generate(prompt, max_tokens, temperature, top_p, seed)
                p_tps = round(p_toks / (meta["prefill_ms"] / 1000.0), 1) if meta["prefill_ms"] > 0 else 0.0
                self._send_json(200, {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks},
                    "timings": {
                        "prompt_per_second": p_tps,
                        "predicted_per_second": round(meta["tok_s"], 1),
                        "draft_n_accepted": meta.get("accepted", 0),
                        "draft_n": meta.get("drafted", 0),
                    },
                })
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "olmicro-2.7b-base"))
    ap.add_argument("--draft-dir", default="")
    ap.add_argument("--spec-k", type=int, default=4)
    ap.add_argument("--shader-dir", default=str(ROOT / "shaders"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--max-ctx", type=int, default=8192)
    args = ap.parse_args()

    eng = EngineClient(args.model_dir, args.shader_dir, args.max_ctx, args.draft_dir, args.spec_k)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng, pathlib.Path(args.model_dir).name))

    def _shutdown(signum, frame):
        eng.close()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"Serving {pathlib.Path(args.model_dir).name} on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        eng.close()


if __name__ == "__main__":
    main()
