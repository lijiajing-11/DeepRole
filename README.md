# DeepRole v9.0 · AI 多角色对话系统

> 一个基于 RAG 的多角色 AI 对话系统，支持 5 类专业角色 × 3 种人格风格，结合向量检索、关键词召回、实时搜索与大模型流式输出，实现有知识支撑的角色扮演对话。

---

## 功能亮点

| 特性 | 说明 |
|------|------|
| 🎭 **15 种对话风格** | 5 角色 × 3 人格（默认 / 暴躁老哥 / 知性姐姐） |
| 🔍 **4 路并行召回** | Milvus 向量 + BM25 关键词 + Redis 缓存 + DuckDuckGo 实时 |
| 🧠 **两阶段精排** | BGE-M3 1024 维向量编码 → BGE-Reranker-v2-m3 交叉编码重排 |
| ⚡ **查询双重优化** | 查询改写（口语→规范）+ 查询扩写（多角度生成） |
| 📡 **SSE 流式输出** | 逐字流式返回，体感响应 < 1s |
| 🗃️ **2731 条专业知识库** | 法律 / 医学 / 投资 / 奶茶配方 领域文档 |
| 🏆 **金句墙 & 成就系统** | 收藏对话、解锁成就、生成分享卡片 |
| 🔗 **对话分享** | 一键生成可分享的对话链接 |

---

## 系统架构

```
用户提问
    │
    ▼
┌─────────────────────────────────┐
│       查询优化层                 │
│  查询改写  │  查询扩写           │
│ 口语→规范  │  多角度生成         │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                  多路并行召回                         │
│  Milvus(向量) │ BM25(关键词) │ Redis(缓存) │ 互联网  │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│     RRF 融合排序 + 去重          │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│   BGE-Reranker-v2-m3 精排       │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│   DeepSeek V3 生成 (SSE 流式)   │
└─────────────────────────────────┘
    │
    ▼
  用户看到回复
```

---

## 角色体系

| 角色 | 知识库 | 应用场景 |
|------|--------|---------|
| 🤝 虚拟朋友 | 通用 | 日常闲聊、情感陪伴 |
| 🧠 心理医生 | 罕见病指南、心理学 | 情绪疏导、心理支持 |
| ⚖️ 律师 | 民法典侵权编 | 法律咨询、权益保护 |
| 📈 投资分析师 | 招股说明书、财报 | 投资分析、市场解读 |
| 🧋 奶茶师 | 奶茶配方大全 | 饮品推荐、配方查询 |

每个角色支持 3 种人格切换：**默认** / **暴躁老哥** / **知性姐姐**

---

## 技术栈

| 层次 | 技术选型 |
|------|---------|
| Web 框架 | FastAPI + Uvicorn |
| 向量数据库 | Milvus 2.5（Docker） |
| 向量模型 | BGE-M3（1024 维） |
| 关键词检索 | BM25 + jieba 分词 |
| 重排序模型 | BGE-Reranker-v2-m3 |
| 缓存 | Redis |
| 关系数据库 | MySQL 8.0 |
| 大语言模型 | DeepSeek V3（SiliconFlow） |
| 互联网搜索 | DuckDuckGo API |
| 前端 | 原生 HTML / CSS / JS（SSE） |

---

## 项目截图

| Milvus Schema | 向量搜索 | 知识库数据 |
|:---:|:---:|:---:|
| ![](screenshots/01_Attu_Schema.png) | ![](screenshots/02_Attu_Vector_Search.png) | ![](screenshots/03_Attu_Data.png) |

| 性能测试（JMeter） | API 测试（Postman） | 对话界面 |
|:---:|:---:|:---:|
| ![](screenshots/04_JMeter.png) | ![](screenshots/05_Postman.png) | ![](screenshots/06_Browser_Chat.png) |

---

## 快速开始

### 环境要求

- Python 3.10+
- Docker（运行 Milvus）
- MySQL 8.0
- Redis

### 依赖安装

```bash
pip install fastapi uvicorn pymilvus redis pymysql requests FlagEmbedding sentence-transformers jieba rank_bm25 numpy
```

### 配置

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入你的 SiliconFlow API Key
# SILICONFLOW_API_KEY=your_key_here
```

### 启动服务

**1. 启动 Docker 容器**
```bash
docker start milvus-etcd
docker start milvus-minio
docker start milvus-standalone
```

**2. 启动 Redis**（Windows）
```powershell
Start-Process redis-server.exe redis.windows.conf
```

**3. 启动应用**
```bash
python main.py
```

访问 `http://localhost:8000` 开始对话。

---

## 项目结构

```
DeepRole/
├── main.py                 # FastAPI 主服务（路由、对话逻辑、系统自检）
├── retrieval/              # 检索模块
│   ├── milvus_search.py    # 向量检索
│   ├── bm25_search.py      # BM25 关键词检索
│   ├── cache_search.py     # Redis 缓存检索
│   ├── hybrid_search.py    # 混合检索融合
│   ├── multi_recall.py     # 多路召回协调
│   ├── rewrite_query.py    # 查询改写
│   ├── query_expand.py     # 查询扩写
│   └── web_search.py       # 互联网实时搜索
├── validation/
│   └── post_check.py       # 安全过滤与角色一致性校验
├── utils/
│   ├── import_knowledge.py # 知识库导入工具
│   └── build_bm25_index.py # BM25 索引构建
├── templates/              # 前端页面
│   ├── chat.html           # 对话主界面
│   ├── dashboard.html      # 仪表盘
│   ├── login.html          # 登录页
│   └── share.html          # 对话分享页
├── knowledge_docs/         # 原始知识库文档
│   ├── civil_code_tort.pdf        # 民法典侵权编
│   ├── rare_disease_guide.pdf     # 罕见病指南
│   ├── financial_report_2026q1.pdf # 财报
│   └── milktea_recipes.txt        # 奶茶配方
├── screenshots/            # 系统截图
├── .env.example            # 环境变量模板
└── start.bat               # Windows 一键启动脚本
```

---

## 核心设计亮点

**1. 多路召回 + RRF 融合**

同一问题触发 4 路并行检索，通过 Reciprocal Rank Fusion 算法融合排序，兼顾语义相似性与关键词精确匹配。

**2. 两阶段精排**

BGE-M3 双编码器做粗排（效率高），BGE-Reranker 交叉编码器做精排（精度高），在速度与质量之间取得平衡。

**3. 连接容错降级**

Milvus / Redis 不可用时自动降级，系统仍可正常运行，保障服务稳定性。

**4. 角色×人格解耦设计**

角色决定知识库来源和专业边界，人格决定表达风格，两者正交组合，无需为每种组合单独维护提示词。

---

## 作者

**李嘉靖**  
GitHub: [@lijiajing-11](https://github.com/lijiajing-11)
