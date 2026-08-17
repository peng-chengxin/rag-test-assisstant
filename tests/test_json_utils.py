import json

import pytest

from src.json_ut好的！请问你指的是打开了什么？如果是文件或项目，可以告诉我具体内容，我来帮你看看或处理。如果是某个功能或界面，有问题的话也可以直接说。ils import story_to_json


class TestStoryToJson:
    """测试 src/json_utils.py 中的纯函数 story_to_json"""

    def test_basic_story(self):
        result = story_to_json("  县级光伏补贴政策怎么申请  ")
        data = json.loads(result)
        assert data["input"]["story"] == "县级光伏补贴政策怎么申请"
        assert data["input"]["type"] == "user_query"
        assert "meta" not in data

    def test_with_extra(self):
        extra = {"source": "web", "time": "2024-06-07"}
        result = story_to_json("问题", extra=extra)
        data = json.loads(result)
        assert data["meta"] == extra

    def test_empty_story(self):
        result = story_to_json("")
        data = json.loads(result)
        assert data["input"]["story"] == ""

    def test_whitespace_trimmed(self):
        result = story_to_json("   \n\t  ")
        data = json.loads(result)
        assert data["input"]["story"] == ""

    def test_unicode_not_escaped(self):
        result = story_to_json("中文测试")
        # ensure_ascii=False 时中文应原样保留
        assert "中文测试" in result

    def test_extra_none_is_ignored(self):
        result = story_to_json("问题", extra=None)
        data = json.loads(result)
        assert "meta" not in data
