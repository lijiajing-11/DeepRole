### 文件 5: `milvus_search.py`（直接全选覆盖）
# ============================================
# milvus_search.py - Milvus向量检索引擎
# 技术亮点：
# 1. BGE-M3向量编码（1024维）
# 2. 角色过滤（只检索指定角色的知识）
# 3. 内积相似度（等价于余弦相似度）
# =================================

import os
from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer

# 全局变量（懒加载）
_model = None
_collection = None
_milvus_available = None  # None=未检测, True=可用, False=不可用（不再重试）

# 模型路径：优先环境变量，回退默认值
BGE_MODEL_PATH = os.getenv("BGE_MODEL_PATH", r"D:\2309A nlp 上课软件\BGE-m3\bge-m3")


def _get_model():
    """懒加载BGE-M3模型（首次使用时加载）"""
    global _model
    if _model is None:
        _model = SentenceTransformer(BGE_MODEL_PATH)
    return _model


def _get_collection():
    """获取Milvus知识库集合，失败后标记不可用避免重复10s超时"""
    global _collection, _milvus_available
    if _milvus_available is False:
        return None
    if _collection is not None:
        return _collection
    try:
        token = os.environ.get("MILVUS_TOKEN", "root:Milvus")
        connections.connect(host="127.0.0.1", port="19530", token=token, timeout=3)
        _collection = Collection("knowledge_base")
        _collection.load()
        _milvus_available = True
    except Exception as e:
        print(f"Milvus不可用，后续查询跳过向量检索: {e}")
        _milvus_available = False
        _collection = None
    return _collection


def search_milvus(query: str, role: str = None, top_k: int = 10):
    """
    Milvus 向量检索（语义相似度）
    原理：将查询文本编码为向量，在知识库中找最相似的文档
    """
    try:
        col = _get_collection()
        if col is None:
            return []
        model = _get_model()

        # 1. 将查询文本编码为向量（1024维）
        query_emb = model.encode([query], normalize_embeddings=True)[0]

        # 2. 构建过滤条件（只检索指定角色的知识）
        expr = None
        if role and role != "虚拟朋友":
            expr = f'role_type == "{role}"'

        # 3. Milvus向量检索
        results = col.search(
            data=[query_emb.tolist()],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=top_k,
            expr=expr,
            output_fields=["text", "role_type"]
        )

        # 4. 格式化结果
        formatted = []
        for hits in results:
            for hit in hits:
                formatted.append({
                    "text": hit.entity.get("text"),
                    "score": float(hit.score),
                    "source": "milvus"
                })
        return formatted

    except Exception as e:
        print(f"Milvus检索失败: {e}")
        return []