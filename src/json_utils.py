import json

def story_to_json(story: str, extra: dict = None) -> str:
    """
    接收用户输入的 story，导出标准 JSON 字符串
    
    参数:
        story: 用户原始输入文本
        extra: 可选的附加字段（如来源、时间、类型等）
    
    返回:
        JSON 格式的字符串（UTF-8，中文不转义）
    """
    data = {
        "input": {
            "story": story.strip(),
            "type": "user_query"
        }
    }
    
    if extra:
        data["meta"] = extra
    
    return json.dumps(data, ensure_ascii=False, indent=2)


# ========== 使用示例 ==========
if __name__ == "__main__":
    # 基础用法
    user_story = "县级光伏补贴政策怎么申请"
    json_output = story_to_json(user_story)
    print(json_output)

    # 带附加信息
    json_output = story_to_json(
        story="县级光伏补贴政策怎么申请",
        extra={"source": "web", "time": "2024-06-07"}
    )
    print(json_output)