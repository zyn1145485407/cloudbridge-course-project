import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import ChatHandler


class ApiContractTests(unittest.TestCase):
    def test_chat_requires_bearer_token(self):
        self.assertFalse(ChatHandler._is_authorized(""))
        self.assertFalse(ChatHandler._is_authorized("Token abc"))
        self.assertTrue(ChatHandler._is_authorized("Bearer sk_customer_20260304"))

    def test_success_response_matches_competition_contract(self):
        answer = ChatHandler._build_success_response(
            payload={"question": "物流一直显示待揽收，是什么原因？", "session_id": "kf_session_889900"},
            agent_answer=_FakeAnswer("您好，物流显示待揽收，一般是等待快递员上门取件。"),
        )

        self.assertEqual(answer["code"], 0)
        self.assertEqual(answer["msg"], "success")
        self.assertEqual(answer["data"]["answer"], "您好，物流显示待揽收，一般是等待快递员上门取件。")
        self.assertEqual(answer["data"]["session_id"], "kf_session_889900")
        self.assertIsInstance(answer["data"]["timestamp"], int)

    def test_request_images_list_uses_first_base64_image(self):
        payload = {"question": "请看图", "images": ["data:image/png;base64,AAAA"]}

        self.assertEqual(ChatHandler._extract_image(payload), "data:image/png;base64,AAAA")


class _FakeAnswer:
    def __init__(self, text: str):
        self.text = text
        self.pictures = []
        self.confidence = 0.9
        self.evidence = []


if __name__ == "__main__":
    unittest.main()
