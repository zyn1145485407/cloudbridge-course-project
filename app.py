import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from cloudbridge.agent import CustomerServiceAgent
from cloudbridge.config import ProjectPaths
from cloudbridge.rag import KnowledgeBase


PATHS = ProjectPaths.discover()
AGENT = CustomerServiceAgent(KnowledgeBase.from_zip(PATHS.knowledge_zip))


class ChatHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if urlparse(self.path).path == "/health":
            self._json({"status": "ok", "manual_count": len({p.manual for p in AGENT.knowledge_base.passages})})
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/chat":
            self.send_error(404)
            return
        if not self._is_authorized(self.headers.get("Authorization", "")):
            self._json({"code": 401, "msg": "missing or invalid bearer token", "data": {}}, status=401)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        question = payload.get("question") or payload.get("message") or ""
        if not question.strip():
            self._json({"code": 400, "msg": "question is required", "data": {}}, status=400)
            return
        image = self._extract_image(payload)
        answer = AGENT.answer(question, image_base64=image, session_id=payload.get("session_id"))
        self._json(self._build_success_response(payload, answer))

    def log_message(self, format: str, *args) -> None:
        return

    def _json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _is_authorized(value: str) -> bool:
        parts = value.strip().split(" ", 1)
        return len(parts) == 2 and parts[0] == "Bearer" and bool(parts[1].strip())

    @staticmethod
    def _extract_image(payload: dict) -> str | None:
        images = payload.get("images")
        if isinstance(images, list) and images:
            return images[0]
        image = payload.get("image_base64")
        if isinstance(image, str) and image:
            return image
        if isinstance(payload.get("attachments"), list):
            for item in payload["attachments"]:
                if isinstance(item, dict) and item.get("base64"):
                    return item["base64"]
        return None

    @staticmethod
    def _build_success_response(payload: dict, agent_answer) -> dict:
        session_id = payload.get("session_id") or f"kf_session_{uuid.uuid4().hex[:12]}"
        return {
            "code": 0,
            "msg": "success",
            "data": {
                "answer": agent_answer.text,
                "session_id": session_id,
                "timestamp": int(time.time()),
                "pictures": agent_answer.pictures,
                "confidence": round(agent_answer.confidence, 3),
                "evidence": [
                    {"manual": item.manual, "score": round(item.score, 2), "text": item.text[:180]}
                    for item in agent_answer.evidence[:3]
                ],
            },
        }


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), ChatHandler)
    print("CloudBridge Agent API listening on http://127.0.0.1:8000")
    server.serve_forever()


if __name__ == "__main__":
    main()
