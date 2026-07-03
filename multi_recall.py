# ============================================
# multi_recall.py - 多路召回融合器
# 技术亮点：
# 1. 4路并行检索（Milvus/BM25/MySQL/Redis）
# 2. RRF算法融合排序（Google/Bing同款）
# 3. Redis缓存避免重复检索
# ============================================

import hashlib
import json
import redis
from typing import List, Dict
from milvus_search import search_milvus  # 向量语义检索
from hybrid_search import mysql_search  # MySQL关键词检索
from bm25_search import search_bm25  # BM25关键词检索
from cache_search import redis_search  # Redis缓存检索


class MultiPathRetriever:
    """多路召回融合器 - 核心设计思想：取长补短"""

    def __init__(self):
        # 各路召回权重（权重之和=1）
        self.weights = {
            "milvus": 0.5,  # 向量语义检索（主召回，权重最高）
            "bm25": 0.3,  # BM25关键词检索（补充字面匹配）
            "mysql": 0.1,  # MySQL历史对话（经验复用）
            "redis": 0.1  # Redis缓存（快速命中）
        }

        # 初始化Redis客户端（用于缓存）
        try:
            self.redis_client = redis.Redis(host='127.0.0.1', port=6379, decode_responses=True)
            self.redis_client.ping()
            self.redis_available = True
            print("✅ Redis 缓存已启用", flush=True)
        except:
            self.redis_client = None
            self.redis_available = False

    def reciprocal_rank_fusion(self, results_list: dict, k: int = 60):
        """
        RRF (Reciprocal Rank Fusion) 融合算法
        这是目前最先进的召回融合算法，被Google、Bing等搜索引擎使用

        公式: score = Σ(权重 / (k + rank))

        优点：
        1. 不需要归一化分数（不同检索器的分数尺度不同）
        2. 对异常值不敏感
        3. 简单高效
        """
        scores = {}

        for source, results in results_list.items():
            for rank, r in enumerate(results[:10], 1):  # 取前10条
                # RRF核心公式：排名越靠前，分数越高
                rrf_score = self.weights.get(source, 0.1) / (k + rank)
                key = r.get("text", "")[:100]  # 用文本前100字作为去重标识

                if key not in scores:
                    scores[key] = {
                        "text": r["text"],
                        "score": rrf_score,
                        "sources": [source]
                    }
                else:
                    scores[key]["score"] += rrf_score
                    scores[key]["sources"].append(source)

        # 按融合分数降序排序
        sorted_results = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
        return sorted_results

    def search(self, query: str, role: str = None, top_k: int = 5) -> List[Dict]:
        print(f"  >>> 实际检索: {query[:50]}...")
        """
        多路召回主函数
        流程：检查缓存 → 并行检索 → RRF融合 → 保存缓存
        """
        # ========== 1. 检查缓存 ==========
        if self.redis_available:
            try:
                cache_key = f"recall:{hashlib.md5(f'{query}_{role}'.encode()).hexdigest()}"
                cached = self.redis_client.get(cache_key)
                if cached:
                    print(f"💡 缓存命中: {query[:30]}...")
                    return json.loads(cached)
            except:
                pass

        # ========== 2. 四路并行检索 ==========
        print(f"\n🔍 多路召回: {query[:50]}...")

        # 各路召回（可独立失败，互不影响）
        results_milvus = search_milvus(query, role, top_k=10)  # 向量语义检索
        results_bm25 = search_bm25(query, top_k=10)  # BM25关键词检索
        results_mysql = mysql_search(query, top_k=5)  # MySQL历史对话
        results_redis = redis_search(query, top_k=3)  # Redis缓存

        # 打印召回统计
        print(f"  Milvus: {len(results_milvus)}条")
        print(f"  BM25: {len(results_bm25)}条")
        print(f"  MySQL: {len(results_mysql)}条")
        print(f"  Redis: {len(results_redis)}条")

        # 汇总结果
        all_results = {
            "milvus": results_milvus,
            "bm25": results_bm25,
            "mysql": results_mysql,
            "redis": results_redis
        }

        # ========== 3. RRF融合排序 ==========
        fused = self.reciprocal_rank_fusion(all_results)
        final_results = fused[:top_k]

        # ========== 4. 保存到缓存 ==========
        if self.redis_available and final_results:
            try:
                cache_key = f"recall:{hashlib.md5(f'{query}_{role}'.encode()).hexdigest()}"
                self.redis_client.setex(cache_key, 3600, json.dumps(final_results))  # 缓存1小时
                print(f"💾 已缓存: {query[:30]}...")
            except:
                pass

        return final_results


# 全局实例
retriever = MultiPathRetriever()


def multi_path_search(query: str, role: str = None, top_k: int = 5) -> List[Dict]:
    """多路召回统一入口"""
    return retriever.search(query, role, top_k)