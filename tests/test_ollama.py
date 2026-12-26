import httpx
import pytest

from pamyat.config import ensure_local_url
from pamyat.summarize import ollama_client


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://localhost:11434/api/generate")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("error", request=request, response=response)

    def json(self):
        return self.payload


def test_summarize_uses_local_ollama(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(url=url, json=json, timeout=timeout)
        return FakeResponse({"response": "ملخص عربي"})

    monkeypatch.setattr(ollama_client.httpx, "post", fake_post)
    answer = ollama_client.summarize(["[2024] أحمد: مرحبا"])
    assert answer == "ملخص عربي"
    assert captured["url"].startswith("http://localhost:11434")
    assert captured["json"]["model"] == "granite3.2:8b"
    assert captured["json"]["stream"] is False
    assert "مرحبا" in captured["json"]["prompt"]


def test_extract_tasks_parses_fenced_json(monkeypatch):
    payload = '```json\n[{"who":"أحمد","what":"إرسال التقرير","when":"الأحد"}]\n```'
    monkeypatch.setattr(
        ollama_client.httpx,
        "post",
        lambda *args, **kwargs: FakeResponse({"response": payload}),
    )
    tasks = ollama_client.extract_tasks(["..."])
    assert tasks == [{"who": "أحمد", "what": "إرسال التقرير", "when": "الأحد"}]


def test_parse_tasks_json_handles_text_around_array():
    raw = 'هذه هي النتيجة:\n[{"who":"سارة","what":"تجديد الجواز","when":""}]\nشكراً'
    tasks = ollama_client.parse_tasks_json(raw)
    assert tasks[0]["who"] == "سارة"
    assert tasks[0]["when"] == ""


def test_parse_tasks_json_rejects_non_json():
    with pytest.raises(ValueError):
        ollama_client.parse_tasks_json("لا يوجد JSON هنا")


def test_remote_ollama_url_is_rejected():
    with pytest.raises(ValueError):
        ensure_local_url("https://example.com")
    with pytest.raises(ValueError):
        ollama_client.summarize(["x"], url="http://192.168.1.5:11434")


def test_summarize_prompt_uses_fixed_sections(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(json=json)
        return FakeResponse({"response": "ملخص"})

    monkeypatch.setattr(ollama_client.httpx, "post", fake_post)
    ollama_client.summarize(["[2024] أحمد: مرحبا"])
    prompt = captured["json"]["prompt"]
    for heading in ("ملخص", "القرارات", "الوعود والالتزامات", "المواعيد", "نقاط مفتوحة"):
        assert heading in prompt
    assert "Skip a section" in prompt
    assert "do not invent information" in prompt
