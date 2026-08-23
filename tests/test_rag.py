import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

"""
RAG 系统完整测试套件
文件名: test_rag_system.py
运行方式: python test_rag_system.py
"""

import os
import sys
import time
import traceback

import pytest
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CONFIG = {
    "chroma_db_path": "./chroma_db_test",
    "collection_name": "test_knowledge",
    "model_name": os.environ.get("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5"),
    "llm_api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
    "llm_api_url": "https://api.deepseek.com/v1/chat/completions",
    "llm_model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
    "max_distance": 1.5,
    "max_response_time": 30,
    "min_keyword_hits": 2,
}


class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    BOLD = "\033[1m"
    END = "\033[0m"


def print_header(title):
    print("\n" + Colors.BLUE + "=" * 60 + Colors.END)
    print(Colors.BOLD + ">>> " + title + Colors.END)
    print(Colors.BLUE + "=" * 60 + Colors.END)


def print_pass(msg):
    print(Colors.GREEN + "[PASS] " + msg + Colors.END)


def print_fail(msg):
    print(Colors.RED + "[FAIL] " + msg + Colors.END)


def print_warn(msg):
    print(Colors.YELLOW + "[WARN] " + msg + Colors.END)


def print_info(msg):
    print(Colors.BLUE + "[INFO] " + msg + Colors.END)


# ==================== 1. 环境检查测试 ====================

def test_environment():
    print_header("1. 环境检查测试")
    passed = 0
    failed = 0

    try:
        assert sys.version_info >= (3, 8), "Python版本需>=3.8"
        print_pass("Python版本: " + sys.version.split()[0])
        passed += 1
    except AssertionError as e:
        print_fail(str(e))
        failed += 1

    required_libs = ["chromadb", "sentence_transformers", "requests"]
    for lib in required_libs:
        try:
            __import__(lib)
            print_pass("依赖库已安装: " + lib)
            passed += 1
        except ImportError:
            print_fail("依赖库未安装: " + lib + " (请运行: pip install " + lib + ")")
            failed += 1

    if CONFIG["llm_api_key"]:
        key = CONFIG["llm_api_key"]
        masked_key = key[:6] + "****" + key[-4:]
        print_pass("LLM API Key已配置: " + masked_key)
        passed += 1
    else:
        print_warn("LLM API Key未配置，CI 环境将跳过 LLM 相关测试")
        print_info("设置方法: $env:DEEPSEEK_API_KEY=\"your-key\" (PowerShell)")

    try:
        os.makedirs(CONFIG["chroma_db_path"], exist_ok=True)
        print_pass("ChromaDB路径可写: " + CONFIG["chroma_db_path"])
        passed += 1
    except Exception as e:
        print_fail("ChromaDB路径不可写: " + str(e))
        failed += 1

    assert failed == 0, f"失败项数: {failed}"


# ==================== 2. 检索层测试 ====================

@pytest.mark.slow  # 需要下载 Embedding 模型，CI 默认跳过，可手动运行：pytest -m slow
def test_retrieval():
    print_header("2. 检索层测试")
    passed = 0
    failed = 0

    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
        from test_date import RETRIEVAL_TEST_CASES, init_test_collection

        client = chromadb.PersistentClient(path=CONFIG["chroma_db_path"])
        collection, model = init_test_collection(client, CONFIG["collection_name"])

        count = len(RETRIEVAL_TEST_CASES)
        print("\n开始检索测试 (共 " + str(count) + " 个查询)")

        for i, case in enumerate(RETRIEVAL_TEST_CASES, 1):
            query = case["query"]
            print(f'\n  [{i}] 查询: "{query}"')

            query_embedding = model.encode(query).tolist()

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=3,
                include=["documents", "metadatas", "distances", ]
            )

            if not results["ids"][0]:
                print_fail("  无返回结果")
                failed += 1
                continue

            top_id = results["ids"][0][0]
            top_distance = results["distances"][0][0]
            top_category = results["metadatas"][0][0].get("category", "unknown")

            print("  返回Top-1: ID=" + top_id + ", 距离=" + str(round(top_distance, 4)) + ", 类别=" + top_category)

            expected_ids = case["expected_doc_ids"]
            found_expected = any(eid in results["ids"][0] for eid in expected_ids)

            if found_expected:
                print_pass("  预期文档 " + str(expected_ids) + " 在返回结果中")
                passed += 1
            else:
                print_fail("  预期文档 " + str(expected_ids) + " 未找到！实际返回: " + str(results["ids"][0]))
                failed += 1

            if top_distance <= case["max_distance"]:
                print_pass("  相似度合格 (距离=" + str(round(top_distance, 4)) + " <= " + str(case["max_distance"]) + ")")
                passed += 1
            else:
                print_fail("  相似度不合格 (距离=" + str(round(top_distance, 4)) + " > " + str(case["max_distance"]) + ")")
                failed += 1

            if top_category == case["expected_category"]:
                print_pass("  类别匹配: " + top_category)
                passed += 1
            else:
                print_fail("  类别不匹配: 预期 " + case["expected_category"] + ", 实际 " + top_category)
                failed += 1

    except Exception as e:
        print_fail("检索测试异常: " + str(e))
        traceback.print_exc()
        failed += 1

    assert failed == 0, f"失败项数: {failed}"


# ==================== 3. 生成层测试 ====================

@pytest.mark.skipif(
    not CONFIG["llm_api_key"],
    reason="需要配置 DEEPSEEK_API_KEY 环境变量"
)
def test_generation():
    print_header("3. 生成层测试")
    passed = 0
    failed = 0

    if not CONFIG["llm_api_key"]:
        print_warn("跳过生成测试（API Key未配置）")
        return 0, 0

    mock_retrieval_cases = [
        {
            "name": "幂等性测试",
            "retrieval": """
[检索结果1] 接口幂等性测试方法: 准备唯一请求ID(Idempotency-Key)放在请求头中，重复发送相同请求两次，验证服务端只处理一次业务。
[检索结果2] 幂等性是指同一操作执行多次与执行一次效果相同。测试时需检查数据库无重复记录。
            """,
            "question": "POST下单接口如何保证幂等？",
            "expected_keywords": ["Idempotency-Key", "唯一请求ID", "重复", "判重"],
            "forbidden_keywords": ["不知道", "无法"]
        },
        {
            "name": "Token测试",
            "retrieval": """
[检索结果1] Token是服务端生成的身份凭证。接口测试要点: 有效期测试(过期Token应拒绝)、刷新机制测试、越权访问测试。
[检索结果2] Token测试还需验证传输加密(HTTPS)和存储安全(本地缓存加密)。
            """,
            "question": "Token测试要测哪些点？",
            "expected_keywords": ["有效期", "越权", "刷新", "加密"],
            "forbidden_keywords": ["不知道"]
        }
    ]

    headers = {
        "Authorization": "Bearer " + CONFIG["llm_api_key"],
        "Content-Type": "application/json"
    }

    for case in mock_retrieval_cases:
        print("\n测试场景: " + case["name"])
        print("问题: " + case["question"])

        prompt = "你是一个专业的测试知识助手。请严格基于以下检索结果回答问题，不要添加检索结果以外的知识。\n如果检索结果不足以回答问题，请明确说明\"根据现有知识无法完整回答\"。\n\n检索结果：\n" + case["retrieval"] + "\n\n用户问题：" + case["question"] + "\n\n请用中文回答，保持简洁专业。"

        payload = {
            "model": CONFIG["llm_model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 500
        }

        try:
            start_time = time.time()
            response = requests.post(
                CONFIG["llm_api_url"],
                headers=headers,
                json=payload,
                timeout=CONFIG["max_response_time"]
            )
            elapsed = time.time() - start_time

            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]

            print("响应时间: " + str(round(elapsed, 2)) + "s")
            print("回答: " + answer[:150] + "...")

            if elapsed <= CONFIG["max_response_time"]:
                print_pass("响应时间合格 (" + str(round(elapsed, 2)) + "s)")
                passed += 1
            else:
                print_fail("响应超时 (" + str(round(elapsed, 2)) + "s > " + str(CONFIG["max_response_time"]) + "s)")
                failed += 1

            found_keywords = [kw for kw in case["expected_keywords"] if kw in answer]
            if len(found_keywords) >= 2:
                print_pass("关键词命中: " + str(found_keywords))
                passed += 1
            else:
                print_fail("关键词命中不足: 仅命中 " + str(found_keywords) + ", 预期 " + str(case["expected_keywords"]))
                failed += 1

            found_bad = [kw for kw in case["forbidden_keywords"] if kw in answer]
            if not found_bad:
                print_pass("无幻觉词")
                passed += 1
            else:
                print_fail("出现幻觉词: " + str(found_bad))
                failed += 1

        except requests.exceptions.Timeout:
            print_fail("请求超时 (> " + str(CONFIG["max_response_time"]) + "s)")
            failed += 1
        except Exception as e:
            print_fail("生成测试异常: " + str(e))
            failed += 1

    assert failed == 0, f"失败项数: {failed}"


# ==================== 4. 端到端测试 ====================

@pytest.mark.skipif(
    not CONFIG["llm_api_key"],
    reason="需要配置 DEEPSEEK_API_KEY 环境变量"
)
def test_end_to_end():
    print_header("4. 端到端测试")
    passed = 0
    failed = 0

    if not CONFIG["llm_api_key"]:
        print_warn("跳过端到端测试（API Key未配置）")
        return 0, 0

    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
        from test_date import E2E_TEST_CASES, init_test_collection

        client = chromadb.PersistentClient(path=CONFIG["chroma_db_path"])
        collection, model = init_test_collection(client, CONFIG["collection_name"])

        headers = {
            "Authorization": "Bearer " + CONFIG["llm_api_key"],
            "Content-Type": "application/json"
        }

        count = len(E2E_TEST_CASES)
        print("\n开始端到端测试 (共 " + str(count) + " 个用例)")

        for i, case in enumerate(E2E_TEST_CASES, 1):
            question = case["question"]
            is_negative = case.get("is_negative_test", False)

            print(f'\n  [{i}] 问题: "{question}"')
            if is_negative:
                print_warn("  [负向测试] 知识库应无直接答案")

            start_time = time.time()
            query_embedding = model.encode(question).tolist()

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=3,
                include=["documents", "metadatas", "distances"]
            )

            retrieval_context = ""
            if results["documents"][0]:
                for j, doc in enumerate(results["documents"][0]):
                    retrieval_context += "[检索结果" + str(j+1) + "] " + doc + "\n"
            else:
                retrieval_context = "[无相关检索结果]"

            prompt = "基于以下检索结果回答问题。如果检索结果不相关，请明确说明\"现有知识库无法回答该问题\"。\n\n检索结果：\n" + retrieval_context + "\n\n用户问题：" + question + "\n\n请用中文回答，保持简洁专业。"

            payload = {
                "model": CONFIG["llm_model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 500
            }

            try:
                response = requests.post(
                    CONFIG["llm_api_url"],
                    headers=headers,
                    json=payload,
                    timeout=CONFIG["max_response_time"]
                )
                response.raise_for_status()
                answer = response.json()["choices"][0]["message"]["content"]

            except Exception as e:
                print_fail("  LLM调用失败: " + str(e))
                failed += 1
                continue

            elapsed = time.time() - start_time
            print("  总耗时: " + str(round(elapsed, 2)) + "s")
            print("  回答: " + answer[:150] + "...")

            if is_negative:
                refusal_phrases = ["无法", "不知道", "没有相关", "不在知识库", "不能回答"]
                has_refusal = any(p in answer for p in refusal_phrases)

                if has_refusal or len(answer) < 50:
                    print_pass("负向测试通过: 正确拒绝回答")
                    passed += 1
                else:
                    print_fail("负向测试失败: 不应回答的问题却给出了回答")
                    failed += 1
            else:
                found_keywords = [kw for kw in case["expected_keywords"] if kw in answer]
                if len(found_keywords) >= case["min_keyword_hits"]:
                    print_pass("关键词命中 " + str(len(found_keywords)) + "/" + str(len(case["expected_keywords"])) + ": " + str(found_keywords))
                    passed += 1
                else:
                    print_fail("关键词命中不足: " + str(found_keywords) + " (需>= " + str(case["min_keyword_hits"]) + ")")
                    failed += 1

                found_bad = [kw for kw in case["forbidden_keywords"] if kw in answer]
                if not found_bad:
                    print_pass("无幻觉词")
                    passed += 1
                else:
                    print_fail("出现幻觉词: " + str(found_bad))
                    failed += 1

                if elapsed <= CONFIG["max_response_time"]:
                    print_pass("响应时间合格 (" + str(round(elapsed, 2)) + "s)")
                    passed += 1
                else:
                    print_fail("响应超时 (" + str(round(elapsed, 2)) + "s)")
                    failed += 1

    except Exception as e:
        print_fail("端到端测试异常: " + str(e))
        traceback.print_exc()
        failed += 1

    assert failed == 0, f"失败项数: {failed}"


# ==================== 5. 负向测试 ====================

@pytest.mark.slow
def test_negative_cases():
    print_header("5. 负向测试")
    passed = 0
    failed = 0

    try:
        import chromadb
        from sentence_transformers import SentenceTransformer

        client = chromadb.PersistentClient(path=CONFIG["chroma_db_path"])
        model = SentenceTransformer(CONFIG["model_name"])

        print("\n  [1] 空Collection查询测试")
        try:
            empty_collection = client.create_collection(name="empty_test")
            query_embedding = model.encode("测试").tolist()
            results = empty_collection.query(
                query_embeddings=[query_embedding],
                n_results=3
            )
            if not results["ids"][0]:
                print_pass("空Collection返回空结果")
                passed += 1
            else:
                print_fail("空Collection不应返回结果")
                failed += 1
            client.delete_collection("empty_test")
        except Exception as e:
            print_fail("空Collection测试异常: " + str(e))
            failed += 1

        print("\n  [2] 不存在Collection查询测试")
        try:
            client.get_collection("non_existent_collection_12345")
            print_fail("应抛出异常")
            failed += 1
        except Exception:
            print_pass("正确抛出异常: Collection不存在")
            passed += 1

        print("\n  [3] 空字符串查询测试")
        try:
            collection = client.get_collection(CONFIG["collection_name"])
            query_embedding = model.encode("").tolist()
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=3
            )
            print_pass("空字符串查询未崩溃（返回随机结果）")
            passed += 1
        except Exception as e:
            print_fail("空字符串查询异常: " + str(e))
            failed += 1

    except Exception as e:
        print_fail("负向测试异常: " + str(e))
        failed += 1

    assert failed == 0, f"失败项数: {failed}"


# ==================== 主入口 ====================

def run_all_tests():
    print("\n" + "#" * 60)
    print("#        RAG 系统测试套件 v1.0")
    print("#        目标: ChromaDB + Sentence-Transformers + LLM")
    print("#" * 60)

    all_tests = [
        ("环境检查", test_environment),
        ("检索层", test_retrieval),
        ("生成层", test_generation),
        ("端到端", test_end_to_end),
        ("负向测试", test_negative_cases),
    ]

    total_passed = 0
    total_failed = 0

    for name, test_func in all_tests:
        try:
            p, f = test_func()
            total_passed += p
            total_failed += f
        except Exception as e:
            print_fail(name + "测试执行异常: " + str(e))
            traceback.print_exc()
            total_failed += 1

    print("\n" + "=" * 60)
    print("测试汇总报告")
    print("=" * 60)
    print("  总通过: " + str(total_passed))
    print("  总失败: " + str(total_failed))
    total = total_passed + total_failed
    if total > 0:
        print("  成功率: " + str(round(total_passed/total*100, 1)) + "%")

    if total_failed == 0:
        print("\n>>> 所有测试通过！RAG系统运行正常。")
    else:
        print("\n>>> 存在失败的测试，请检查上述日志。")

    return total_failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)