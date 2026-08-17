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
    def _set_provider(
        self,
        rag_with_llm,
        monkeypatch,
        provider,
        api_key_attr,
        key_value,
        model_attr=None,
        model_value=None,
    ):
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
        assert (
            config["url"]
            == "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        )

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
