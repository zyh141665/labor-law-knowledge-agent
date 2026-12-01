# 劳动法知识库 Agent

通过自然语言查询《劳动法》《劳动合同法》相关条文，查看带原文出处的回答。涉及加班费时，Agent 会补问缺失条件，后端按已核验的日期分类和用户提供的数据计算金额，并给出逐日明细。

## 体验示例

- 问「用人单位可以在什么条件下约定试用期？」并展开引用，查看对应法条原文。
- 问「我有一天休息日加班，怎么计算加班费？」查看 Agent 会追问哪些条件，再补齐日期、计算基数和加班时长等信息。

## 我的实现

- **混合检索与引用校验** — 对两部法律的 205 条条文建立中文向量与 BM25 索引。通过检索门控筛选证据，使用 Pydantic 校验答案结构，再核对来源 ID 与引用原文。
- **工具调用与确定性计算** — 用 LangGraph 编排 DeepSeek、法条检索、官方日历查询和加班费工具。模型负责提取参数与追问，金额由后端按规则计算。
- **会话与记忆** — 使用 SQLite Checkpoint 保存会话状态，SQLite Store 持久化跨会话记忆。记忆写入需经规则检查与用户确认，后端使用一次性审核编号校验提交。
- **前后端与身份校验** — Streamlit 提供登录和问答，FastAPI 校验令牌与会话归属。HTTP 接口支持普通请求和 SSE 阶段事件，并记录请求 ID。

**技术栈** Python、DeepSeek、LangGraph、BGE、BM25、Pydantic、FastAPI、Streamlit、SQLite。

## 本地运行

以下命令适用于 Windows CMD 和 Python 3.13。创建环境并准备项目配置。

```cmd
git clone https://github.com/zyh141665/labor-law-knowledge-agent.git
cd labor-law-knowledge-agent
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy projects\enterprise_knowledge_agent\.env.example projects\enterprise_knowledge_agent\.env
```

在 `projects/enterprise_knowledge_agent/.env` 中填写 `DEEPSEEK_API_KEY` 和可用模型。模型服务需支持 Responses API、工具调用和结构化输出。首次建索引会下载 Embedding 模型。

```cmd
.venv\Scripts\python.exe -m projects.enterprise_knowledge_agent.scripts.build_index
.venv\Scripts\python.exe -m projects.enterprise_knowledge_agent.scripts.run_backend
```

另开 CMD，从仓库根目录启动前端。打开 [问答页面](http://127.0.0.1:8502)，注册并登录。[接口文档](http://127.0.0.1:8000/docs) 随后端提供。

```cmd
.venv\Scripts\python.exe -m projects.enterprise_knowledge_agent.scripts.run_frontend --port 8502
```

## 验证与范围

2026 年 11 月 2 日的公开版本通过 **203 项离线测试**，覆盖账号隔离、记忆审核、检索、日历与加班费工具。测试使用替身模型和临时数据。[架构与测试入口](projects/enterprise_knowledge_agent/README.md)

回答用于辅助查阅，具体适用仍需核实法条时效、地区和个案事实。加班费计算依赖官方日历来源，来源无法访问或无法解析时会停止计算。[日历与计算范围](projects/enterprise_knowledge_agent/docs/OVERTIME_TOOLS.md)
