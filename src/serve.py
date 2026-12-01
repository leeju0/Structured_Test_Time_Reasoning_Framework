import argparse
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
import logging
import os
import core
from llama_cpp import Llama
from core import init_llm, create_call_slm
from config import get_settings, apply_cuda_visible_devices

logger = logging.getLogger("Structured_Test_Time_Reasoning_Framework")


class StreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _write_ndjson(self, obj: dict):
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except Exception as e:
            logger.warning("stream write failed: %s", e)
            raise

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send_json(200, {"status": "ok"})
        return self._send_json(404, {"error": "not_found"})

    def do_POST(self):
        if self.path != "/solve":
            return self._send_json(404, {"error": "not_found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8") or "{}")
            prompt = req.get("prompt", "")
            if not isinstance(prompt, str) or not prompt.strip():
                return self._send_json(400, {"error": "prompt(string) is required"})
        except Exception as e:
            return self._send_json(400, {"error": f"invalid json: {e}"})

        # Start NDJSON streaming response
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        # No Content-Length for streaming
        self.end_headers()

        # Monkey-patch event emitter to stream to client
        original_emit = getattr(agent_core, "_emit_event", None)

        def patched_emit(event_type: str, payload: dict):
            self._write_ndjson({"type": event_type, "payload": payload})

        try:
            if original_emit is not None:
                agent_core._emit_event = patched_emit  # type: ignore[attr-defined]
            # Run core solve
            result = agent_core.solve(prompt.strip())
            # Send final record aligned with JSONL schema
            final_record = {
                "input": result.get("problem"),
                "final_answer": result.get("final_answer"),
                "reason": result.get("final_reason"),
                "initial_dag": result.get("initial_dag"),
                "final_dag": result.get("final_dag"),
            }
            self._write_ndjson({"type": "final_record", "payload": final_record})
        except Exception as e:
            self._write_ndjson({"type": "error", "payload": {"message": str(e)}})
        finally:
            if original_emit is not None:
                agent_core._emit_event = original_emit  # type: ignore[attr-defined]


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Cognitive_Agent HTTP NDJSON streaming server")
    parser.add_argument("--host", type=str, default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    # Initialize LLM ONCE (reused for all requests)
    settings = get_settings()
    apply_cuda_visible_devices(settings)
    logger.info("Loading LLM from %s (CUDA_VISIBLE_DEVICES=%s)", settings.model_path, os.environ.get("CUDA_VISIBLE_DEVICES"))
    llm = Llama(
        model_path=settings.model_path,
        n_gpu_layers=settings.n_gpu_layers,
        n_ctx=settings.n_ctx,
        verbose=settings.verbose,
    )
    call_slm = create_call_slm(llm)
    init_llm(llm, call_fn=call_slm)

    httpd = HTTPServer((args.host, args.port), StreamHandler)
    logger.info("Listening on http://%s:%d", args.host, args.port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()


