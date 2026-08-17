import json
from unittest import mock

import pytest


@pytest.fixture(scope="module")
def query_rag():
    """
    src/query_rag.py 在模块级会实例化 SentenceTransformerEmbeddingFunction 并创建 ChromaDB Client。
    为避免下载模型 / 创建本地 DB，先 mock 相关依赖再导入模块。
    """
    with mock.patch("chromadb.PersistentClient"):
        with mock.patch(
            "chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"
        ):
            import src.query_rag as qr

            yield qr


class TestBuildPrompt:
    def test_prompt_contains_question_and_context(self, query_rag):
        prompt = query_rag.build_prompt("这是参考内容", "用户问题")
        assert "这是参考内容" in prompt
        assert "用户问题" in prompt
        assert "你是一个专业的金融合规知识助手" in prompt

    def test_prompt_cleans_crlf(self, query_rag):
        prompt = query_rag.build_prompt("line1\r\nline2", "Q")
        assert "line1\nline2" in prompt
        assert "\r\n" not in prompt

    def test_prompt_escapes_triple_quotes(self, query_rag):
        context = '这里包含"""三引号"""'
        prompt = query_rag.build_prompt(context, "Q")
        assert '"""' not in prompt
        assert '"三引号"' in prompt

    def test_prompt_strips_context_whitespace(self, query_rag):
        prompt = query_rag.build_prompt("  context  ", "Q")
        assert "  context  " not in prompt
        assert "context" in prompt


class TestStoryToJsonWithContext:
    def test_story_to_json_with_context(self, query_rag):
        result = query_rag.story_to_json(
            "用户问题", context="检索结果", extra={"source": "chroma_db"}
        )
        data = json.loads(result)
        assert data["input"]["story"] == "用户问题"
        assert data["retrieval"]["context"] == "检索结果"
        assert data["retrieval"]["source"] == "chroma_db"
        assert data["retrieval"]["method"] == "vector_similarity"
        assert data["meta"]["source"] == "chroma_db"

    def test_story_to_json_without_context(self, query_rag):
        result = query_rag.story_to_json("问题")
        data = json.loads(result)
        assert data["input"]["story"] == "问题"
        assert "retrieval" not in data

    def test_story_to_json_unicode_preserved(self, query_rag):
        result = query_rag.story_to_json("中文", context="上下文")
        assert "中文" in result
        assert "上下文" in result
