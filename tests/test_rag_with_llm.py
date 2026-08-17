from unittest import mock

import pytest
import requests


@pytest.fixture(scope="module")
def rag_with_llm():
    """
    src/rag_with_llm.py 在模块级会创建 ChromaDB PersistentClient。
    单元测试不需要真实 DB，先 mock 再导入。
    """
    with mock.patch("chromadb.PersistentClient"):
        import src.rag_with_llm as r

        yield r


class TestGetLlmConfig:
    def _set_provider(self, rag_with_llm, monkeypatch, provider, api_key_attr, key_value, model_attr=None, model_value=None):
        """辅助方法：设置 provider 和相关密钥/模型常量。"""
        rag_with_llm.LLM_PROVIDER = provider
        monkeypatch.setattr(rag_with_llm, api_key_attr, key_value)
        if model_attr:
            monkeypatch.setattr(rag_with_llm, model_attr, model_value)

    def test_deepseek_config(self, rag_with_llm, monkeypatch):
        self._set_provider(
            rag_with_llm,
            monkeypatch,
            "deepseek",
            "DEEPSEEK_API_KEY",
            "sk-deepseek",
            "DEEPSEEK_MODEL",
            "deepseek-chat",
        )
        config = rag_with_llm.get_llm_config()
        assert config["api_key"] == "sk-deepseek"
        assert config["model"] == "deepseek-chat"
        assert config["url"] == "https://api.deepseek.com/v1/chat/completions"
        assert config["headers"]["Authorization"] == "Bearer sk-deepseek"

    def test_siliconflow_config(self, rag_with_llm, monkeypatch):
        self._set_provider(
            rag_with_llm,
            monkeypatch,
            "siliconflow",
            "SILICONFLOW_API_KEY",
            "sk-silicon",
            "SILICONFLOW_MODEL",
            "Qwen/Qwen2.5-7B-Instruct",
        )
        config = rag_with_llm.get_llm_config()
        assert config["api_key"] == "sk-silicon"
        assert config["model"] == "Qwen/Qwen2.5-7B-Instruct"
        assert config["url"] == "https://api.siliconflow.cn/v1/chat/completions"

    def test_zhipu_config(self, rag_with_llm, monkeypatch):
        self._set_provider(
            rag_with_llm,
            monkeypatch,
            "zhipu",
            "ZHIPU_API_KEY",
            "sk-zhipu",
            "ZHIPU_MODEL",
            "glm-4-flash",
        )
        config = rag_with_llm.get_llm_config()
        assert config["api_key"] == "sk-zhipu"
        assert config["model"] == "glm-4-flash"
        assert config["url"] == "https://open.bigmodel.cn/api/paas/v4/chat/completions"

    def test_openai_config(self, rag_with_llm, monkeypatch):
        self._set_provider(
            rag_with_llm,
            monkeypatch,
            "openai",
            "OPENAI_API_KEY",
            "sk-openai",
            "OPENAI_MODEL",
            "gpt-4o",
        )
        config = rag_with_llm.get_llm_config()
        assert config["api_key"] == "sk-openai"
        assert config["model"] == "gpt-4o"
        assert config["url"] == "https://api.openai.com/v1/chat/completions"

    def test_tongyi_config(self, rag_with_llm, monkeypatch):
        self._set_provider(
            rag_with_llm,
            monkeypatch,
            "tongyi",
            "TONGYI_API_KEY",
            "sk-tongyi",
            "TONGYI_MODEL",
            "qwen-turbo",
        )
        config = rag_with_llm.get_llm_config()
        assert config["api_key"] == "sk-tongyi"
        assert config["model"] == "qwen-turbo"
        assert config["url"] == "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"

    def test_unsupported_provider(self, rag_with_llm, monkeypatch):
        rag_with_llm.LLM_PROVIDER = "unknown"
        with pytest.raises(ValueError, match="不支持的 LLM 提供商"):
            rag_with_llm.get_llm_config()


class TestAskLlm:
    def test_ask_llm_no_api_key(self, rag_with_llm, monkeypatch):
        rag_with_llm.LLM_PROVIDER = "deepseek"
        monkeypatch.setattr(rag_with_llm, "DEEPSEEK_API_KEY", "")
        result = rag_with_llm.ask_llm("问题", "上下文")
        assert "未配置 API Key" in result

    def test_ask_llm_deepseek_success(self, rag_with_llm, monkeypatch):
        rag_with_llm.LLM_PROVIDER = "deepseek"
        monkeypatch.setattr(rag_with_llm, "DEEPSEEK_API_KEY", "sk-deepseek")
        monkeypatch.setattr(rag_with_llm, "DEEPSEEK_MODEL", "deepseek-chat")

        mock_resp = mock.Mock()
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "这是回答"}}]
        }
        mock_resp.raise_for_status = mock.Mock()

        with mock.patch("requests.post", return_value=mock_resp) as mock_post:
            result = rag_with_llm.ask_llm("问题", "上下文")
            assert result == "这是回答"
            mock_post.assert_called_once()
            _, kwargs = mock_post.call_args
            payload = kwargs["json"]
            assert payload["model"] == "deepseek-chat"
            assert payload["temperature"] == 0.7
            assert payload["messages"][0]["role"] == "system"
            assert "上下文" in payload["messages"][1]["content"]
            assert "问题" in payload["messages"][1]["content"]
            assert kwargs["timeout"] == 30

    def test_ask_llm_tongyi_success(self, rag_with_llm, monkeypatch):
        rag_with_llm.LLM_PROVIDER = "tongyi"
        monkeypatch.setattr(rag_with_llm, "TONGYI_API_KEY", "sk-tongyi")
        monkeypatch.setattr(rag_with_llm, "TONGYI_MODEL", "qwen-turbo")

        mock_resp = mock.Mock()
        mock_resp.json.return_value = {"output": {"text": "通义回答"}}
        mock_resp.raise_for_status = mock.Mock()

        with mock.patch("requests.post", return_value=mock_resp) as mock_post:
            result = rag_with_llm.ask_llm("问题", "上下文")
            assert result == "通义回答"
            _, kwargs = mock_post.call_args
            payload = kwargs["json"]
            assert "input" in payload
            assert "上下文" in payload["input"]["messages"][1]["content"]
            assert "问题" in payload["input"]["messages"][1]["content"]

    def test_ask_llm_openai_success(self, rag_with_llm, monkeypatch):
        rag_with_llm.LLM_PROVIDER = "openai"
        monkeypatch.setattr(rag_with_llm, "OPENAI_API_KEY", "sk-openai")
        monkeypatch.setattr(rag_with_llm, "OPENAI_MODEL", "gpt-4o-mini")

        mock_resp = mock.Mock()
        mock_resp.json.return_value = {"choices": [{"message": {"content": "OpenAI 回答"}}]}
        mock_resp.raise_for_status = mock.Mock()

        with mock.patch("requests.post", return_value=mock_resp) as mock_post:
            result = rag_with_llm.ask_llm("问题", "上下文")
            assert result == "OpenAI 回答"
            _, kwargs = mock_post.call_args
            payload = kwargs["json"]
            assert payload["model"] == "gpt-4o-mini"
            assert payload["messages"][1]["content"] == "你是一位测试专家。请严格根据以下参考资料，用中文回答用户的问题。\n\n参考资料：\n上下文\n\n用户问题：问题\n\n请用中文回答，简洁明了。如果参考资料不足，请明确说明\"根据现有资料无法确定\"，禁止编造任何法规、条款或案例。"

    def test_ask_llm_timeout(self, rag_with_llm, monkeypatch):
        rag_with_llm.LLM_PROVIDER = "deepseek"
        monkeypatch.setattr(rag_with_llm, "DEEPSEEK_API_KEY", "sk-deepseek")

        with mock.patch(
            "requests.post", side_effect=requests.exceptions.Timeout
        ):
            result = rag_with_llm.ask_llm("问题", "上下文")
            assert "LLM 调用失败" in result

    def test_ask_llm_http_error(self, rag_with_llm, monkeypatch):
        rag_with_llm.LLM_PROVIDER = "deepseek"
        monkeypatch.setattr(rag_with_llm, "DEEPSEEK_API_KEY", "sk-deepseek")

        with mock.patch(
            "requests.post", side_effect=requests.exceptions.HTTPError("boom")
        ):
            result = rag_with_llm.ask_llm("问题", "上下文")
            assert "LLM 调用失败" in result


class TestQueryKnowledge:
    def test_query_knowledge_success(self, rag_with_llm, monkeypatch):
        fake_embedder = mock.Mock()
        fake_embedder.encode.return_value = [0.1, 0.2, 0.3]
        monkeypatch.setattr(rag_with_llm, "SentenceTransformer", mock.Mock(return_value=fake_embedder))

        fake_collection = mock.Mock()
        fake_collection.query.return_value = {
            "documents": [["doc-1", "doc-2"]],
            "distances": [[0.11, 0.22]],
            "metadatas": [[{"source": "unit"}, {"source": "unit"}]],
            "ids": [["id-1", "id-2"]],
        }

        fake_client = mock.Mock()
        fake_client.get_collection.return_value = fake_collection
        monkeypatch.setattr(rag_with_llm.chromadb, "PersistentClient", mock.Mock(return_value=fake_client))

        results = rag_with_llm.query_knowledge("测试问题")

        assert results["documents"][0] == ["doc-1", "doc-2"]
        assert results["ids"][0] == ["id-1", "id-2"]
        fake_embedder.encode.assert_called_once_with("测试问题")
        fake_collection.query.assert_called_once_with(
            query_embeddings=[[0.1, 0.2, 0.3]],
            n_results=rag_with_llm.TOP_K,
        )

    def test_query_knowledge_handles_exception(self, rag_with_llm, monkeypatch):
        monkeypatch.setattr(
            rag_with_llm,
            "SentenceTransformer",
            mock.Mock(side_effect=RuntimeError("embedding failed")),
        )

        results = rag_with_llm.query_knowledge("错误问题")

        assert results["documents"] == [[]]
        assert results["distances"] == [[]]
        assert results["metadatas"] == [[]]
        assert results["ids"] == [[]]
