import os
from dotenv import load_dotenv

load_dotenv()

os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

import chromadb
from chromadb.utils import embedding_functions


EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")


def main():
    print(os.environ.get("HF_ENDPOINT"))
    print(f"使用嵌入模型: {EMBEDDING_MODEL}")

    client = chromadb.PersistentClient(path="./test_knowledge_db")

    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
        device="cpu"  # 金融合规 MVP 阶段默认 CPU；如有 GPU 可改为 cuda
    )

    collection_name = "test_knowledge"
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_func
    )

    documents = [
        "接口:POST /api/v1/login | 参数:username, password | 返回:token",
        "接口:GET /api/v1/orders | 参数:page, size | 需要Header:Authorization",
        "幂等性测试:Header携带Idempotency-Key,重复请求返回相同结果",
        "测试环境:dev地址 http://dev.api.com | 账号:tester/test123",
        "Postman断言:pm.test('状态码200', function(){ pm.response.to.have.status(200)})",
        """幂等性:是指同一个操作执行多次和执行一次的效果相同。
        测试方法：
        1. 重复提交：连续快速点击提交按钮，验证只产生一条记录
        2. 网络超时重试：模拟网络超时后客户端自动重试，服务端应去重
        3. 并发请求：同时发送多个相同请求，结果应一致
        4. 数据库验证：检查数据库没有重复数据
        常见实现：唯一请求ID（Idempotency-Key）、Token机制、数据库唯一索引""",
        """HTTP接口测试方法：
    GET请求：用于获取资源，参数放在URL中，测试要点包括参数校验、分页、排序
    POST请求：用于创建资源，参数放在Body中，测试要点包括必填字段、数据类型、长度限制
    PUT请求：用于全量更新，测试要点包括资源是否存在、字段完整性
    PATCH请求：用于部分更新，测试要点包括只传部分字段、其他字段不变
    DELETE请求：用于删除资源，测试要点包括删除后再次删除（幂等）、关联数据处理
    状态码：200成功、201创建、400请求错误、401未授权、403禁止访问、404不存在、500服务器错误""",
        """Token机制测试：
    Token是服务端生成的身份凭证，用于验证用户身份。
    测试要点：
    1. Token有效期：过期后请求应返回401
    2. Token刷新：刷新Token机制是否正确
    3. Token失效：登出后Token应立即失效
    4. Token篡改：修改Token内容后请求应被拒绝
    5. 多设备登录：同一账号多设备Token是否独立
    6. 权限验证：不同角色Token访问权限不同的接口""",
        """边界值测试方法：
    边界值是输入范围的临界点，缺陷往往集中在边界。
    测试步骤：
    1. 确定输入范围：最小值、最大值、正常值
    2. 确定边界点：刚好等于边界、刚好大于边界、刚好小于边界
    3. 设计用例：
       - 最小值-1（无效）
       - 最小值（有效）
       - 最小值+1（有效）
       - 正常值（有效）
       - 最大值-1（有效）
       - 最大值（有效）
       - 最大值+1（无效）
    示例：年龄字段范围0-150，测试-1、0、1、75、149、150、151""",
        """等价类划分测试：
    将输入数据划分为若干等价类，每类选一个代表测试。
    有效等价类：符合需求规格的输入
    无效等价类：不符合需求规格的输入
    划分原则：
    1. 按数值范围划分：如年龄0-150为一个有效类，<0和>150为两个无效类
    2. 按数值集合划分：如枚举类型
    3. 按条件划分：如必须输入和非必须输入
    4. 按处理方式划分：如不同处理逻辑的分支
    示例：手机号输入，有效类：11位数字；无效类：10位、12位、含字母、含特殊字符""",
        """性能测试核心指标：
    响应时间（RT）：从发送请求到收到响应的时间，通常要求<200ms
    吞吐量（TPS）：每秒处理的事务数，衡量系统处理能力
    并发用户数：同时在线操作的用户数量
    资源利用率：CPU、内存、磁盘、网络的使用率
    错误率：请求失败的比例，通常要求<0.1%
    性能测试类型：
    负载测试：逐步增加负载，找到性能拐点
    压力测试：超过正常负载，测试系统极限
    稳定性测试：长时间运行，测试系统稳定性
    并发测试：多用户同时操作，测试数据一致性""",
        """Python自动化测试框架：
    Pytest：最流行的Python测试框架，支持参数化、Fixture、插件扩展
    Unittest：Python内置单元测试框架，类似JUnit
    Requests：HTTP接口测试库，发送GET/POST/PUT/DELETE请求
    Selenium：Web UI自动化测试，模拟浏览器操作
    Playwright：新一代Web自动化，支持多浏览器、自动等待
    Appium：移动端自动化测试，支持iOS和Android
    Allure：测试报告生成工具，美观的HTML报告
    Jenkins：持续集成工具，定时执行测试任务""",
        """测试用例设计方法：
    1. 等价类划分：减少用例数量，覆盖代表性数据
    2. 边界值分析：聚焦临界点，发现边界缺陷
    3. 错误推测法：基于经验推测易出错场景
    4. 因果图法：处理多个条件组合的情况
    5. 判定表法：系统化表达条件与动作关系
    6. 正交实验法：多因素多水平的最优组合
    7. 场景法：模拟用户操作流程
    8. 状态迁移法：测试系统状态转换
    用例要素：用例ID、标题、前置条件、测试步骤、预期结果、优先级、所属模块""",
        """数据库测试要点：
    数据完整性：主键唯一、外键关联、非空约束、默认值
    数据一致性：事务ACID特性（原子性、一致性、隔离性、持久性）
    SQL注入防护：特殊字符过滤、参数化查询、ORM框架
    性能测试：慢查询优化、索引有效性、连接池配置
    备份恢复：备份策略、恢复测试、RTO/RPO指标
    并发控制：锁机制、死锁检测、乐观锁/悲观锁
    数据迁移：迁移前后数据一致性校验、迁移回滚方案""",
        """安全测试常见漏洞：
    SQL注入：通过输入SQL语句操纵数据库，测试方法：输入单引号、OR 1=1等
    XSS跨站脚本：注入恶意脚本，测试方法：输入<script>标签
    CSRF跨站请求伪造：伪造用户请求，测试方法：检查Token验证
    越权访问：访问无权限的资源，测试方法：修改URL参数中的用户ID
    敏感信息泄露：日志、报错信息暴露敏感数据，测试方法：检查日志和错误页面
    密码安全：加密存储、传输加密、复杂度要求、登录失败锁定
    会话管理：Session超时、Cookie安全属性、固定Session攻击""",
        """移动端测试要点：
    兼容性测试：不同品牌、系统版本、屏幕分辨率
    网络测试：WiFi/4G/5G切换、弱网、断网、网络恢复
    电量测试：后台运行耗电、定位服务耗电
    内存测试：内存泄漏、OOM异常、后台清理
    安装卸载：安装包大小、安装时间、卸载残留
    推送测试：推送到达率、点击跳转、定时推送
    权限测试：相机、定位、通讯录权限申请和使用
    手势操作：滑动、捏合、长按、摇一摇
    中断测试：来电、短信、通知、锁屏中断""",
        """接口关联测试（接口依赖）：
    场景：后续接口需要前面接口的返回值
    测试方法：
    1. 提取变量：从上游接口响应中提取关键字段
    2. 传递变量：将提取的值作为下游接口的参数
    3. 验证关联：确认下游接口使用正确值
    Postman实现：
    - 上游Tests中提取：pm.environment.set("token", jsonData.token)
    - 下游URL中使用：{{token}}
    Python实现：
    - 上游response中提取token
    - 下游headers中传入Authorization: Bearer {token}
    常见场景：登录获取Token -> 后续接口使用Token；创建订单获取订单ID -> 查询订单详情""",
        """日志测试要点：
    日志级别：DEBUG、INFO、WARN、ERROR、FATAL，不同环境配置不同级别
    日志内容：操作记录、异常信息、性能数据、安全审计
    日志格式：时间戳、线程ID、日志级别、类名、消息内容
    日志规范：敏感信息脱敏（密码、身份证号）、日志大小控制、日志轮转
    日志分析：ELK（Elasticsearch+Logstash+Kibana）日志收集分析
    测试验证：触发异常后检查日志是否正确记录、日志是否包含堆栈信息""",
        """CI/CD中的测试实践：
    持续集成（CI）：代码合并后自动构建、自动运行单元测试
    持续交付（CD）：通过测试后自动部署到测试环境
    流水线阶段：
    1. 代码提交触发构建
    2. 静态代码扫描（SonarQube）
    3. 单元测试（覆盖率要求>80%）
    4. 接口自动化测试
    5. UI自动化测试（冒烟测试）
    6. 性能测试（基线对比）
    7. 安全扫描
    8. 部署到测试环境
    质量门禁：任一阶段失败则阻断发布
    测试左移：在开发阶段介入测试，提前发现问题""",
        """缺陷管理流程：
    缺陷生命周期：新建 -> 确认 -> 分配 -> 修复 -> 验证 -> 关闭
    缺陷严重程度：
    致命：系统崩溃、数据丢失、核心功能不可用
    严重：主要功能异常、重要流程阻断
    一般：次要功能异常、有替代方案
    轻微：UI问题、建议优化
    缺陷报告要素：
    标题：简洁描述问题
    复现步骤：详细操作步骤，可复现
    预期结果：应该发生什么
    实际结果：实际发生什么
    环境信息：系统版本、浏览器、设备型号
    附件：截图、日志、视频""",
        """AI测试与传统测试的区别：
    测试对象：AI系统具有概率性输出，相同输入可能产生不同结果
    测试方法：需要统计方法评估，如准确率、召回率、F1值
    数据依赖：AI模型质量依赖训练数据，需要测试数据质量
    边界测试：AI的边界是模糊的，需要测试对抗样本
    可解释性：需要验证AI决策的合理性，不能只看结果
    持续测试：模型迭代后需要回归测试，防止性能退化
    A/B测试：对比新旧模型效果，数据驱动决策
    伦理测试：偏见检测、公平性验证、隐私保护""",
        """测试左移（Shift Left）：
    概念：将测试活动提前到开发阶段，尽早发现问题
    实践：
    - 需求评审：测试参与需求分析，识别可测试性
    - 代码审查：关注测试覆盖、代码复杂度
    - 单元测试：开发编写，TDD测试驱动开发
    - 接口契约测试：前后端分离时验证接口契约
    测试右移（Shift Right）：
    概念：在生产环境进行测试，获取真实用户反馈
    实践：
    - 生产环境监控：实时观察系统表现
    - 混沌工程：故意制造故障，验证系统韧性
    - 金丝雀发布：小流量验证后全量发布
    - 用户行为分析：基于真实数据优化测试""",
        """接口文档测试（Swagger/OpenAPI）：
    文档完整性：接口路径、方法、参数、响应、错误码是否完整
    文档准确性：文档描述与实际接口是否一致
    示例验证：文档中的请求示例是否能成功调用
    字段约束：是否标注必填、类型、长度、枚举值
    版本管理：接口变更后文档是否同步更新
    Mock测试：基于文档生成Mock服务，前后端并行开发
    自动化生成：Swagger codegen生成客户端代码
    测试工具：Swagger UI、Postman导入、Apifox""",
        """兼容性测试矩阵：
    浏览器兼容：Chrome、Firefox、Safari、Edge、IE（如需支持）
    操作系统：Windows、macOS、Linux、iOS、Android
    分辨率：1920x1080、1366x768、375x667（移动端）
    网络环境：不同带宽、延迟、丢包率
    数据兼容：新版本读取旧版本数据、降级方案
    第三方依赖：不同版本的库、框架兼容性
    向后兼容：新功能不影响旧功能
    向前兼容：旧版本能处理新版本数据（通常不要求）""",
        """测试报告要素：
    测试概述：测试范围、测试目标、测试时间
    测试环境：硬件环境、软件环境、网络环境
    测试用例统计：总用例数、通过数、失败数、阻塞数、跳过数
    缺陷统计：按严重程度分布、按模块分布、缺陷趋势图
    测试结论：是否达到发布标准、遗留风险
    性能数据：响应时间、吞吐量、资源占用对比
    覆盖率：代码覆盖率、需求覆盖率
    改进建议：发现的问题、优化建议、后续计划
    附件：测试日志、截图、性能报告"""
    ]

    ids = [f"doc_{i:03d}" for i in range(len(documents))]

    metadatas = [
        {"category": "接口测试", "difficulty": "初级"},
        {"category": "接口测试", "difficulty": "初级"},
        {"category": "接口测试", "difficulty": "中级"},
        {"category": "环境配置", "difficulty": "初级"},
        {"category": "工具使用", "difficulty": "初级"},
        {"category": "接口测试", "difficulty": "中级"},
        {"category": "接口测试", "difficulty": "初级"},
        {"category": "接口测试", "difficulty": "中级"},
        {"category": "用例设计", "difficulty": "初级"},
        {"category": "用例设计", "difficulty": "初级"},
        {"category": "性能测试", "difficulty": "中级"},
        {"category": "自动化测试", "difficulty": "中级"},
        {"category": "用例设计", "difficulty": "初级"},
        {"category": "数据库测试", "difficulty": "中级"},
        {"category": "安全测试", "difficulty": "高级"},
        {"category": "移动端测试", "difficulty": "中级"},
        {"category": "接口测试", "difficulty": "中级"},
        {"category": "日志测试", "difficulty": "中级"},
        {"category": "DevOps", "difficulty": "高级"},
        {"category": "测试管理", "difficulty": "初级"},
        {"category": "AI测试", "difficulty": "高级"},
        {"category": "测试策略", "difficulty": "高级"},
        {"category": "接口测试", "difficulty": "中级"},
        {"category": "兼容性测试", "difficulty": "中级"},
        {"category": "测试管理", "difficulty": "初级"}
    ]

    try:
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"完成！存入 {len(documents)} 条知识")
    except Exception as e:
        print(f"【入库失败】{str(e)}")
        print("常见原因：1. 已有同名不同维度的 collection 2. ids 与已有记录冲突")


if __name__ == "__main__":
    main()
