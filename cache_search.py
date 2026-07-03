# ============================================
# cache_search.py - Redis缓存检索引擎
# 用途：缓存检索结果，避免重复计算
# 效果：相同问题第二次查询毫秒级响应
# ============================================

import redis
import hashlib
import json

_redis_client = None


def _get_redis():
    """获取Redis客户端"""
    global _redis_client
    if _redis_client is None:
        try:
            _redis_client = redis.Redis(host='127.0.0.1', port=6379, decode_responses=True)
            _redis_client.ping()
        except:
            _redis_client = None
    return _redis_client


def redis_search(query: str, top_k: int = 10):
    """
    Redis 缓存检索
    原理：用查询文本的MD5作为key，直接返回之前缓存的结果
    """
    try:
        r = _get_redis()
        if r is None:
            return []

        # 生成缓存键
        cache_key = f"search_cache:{hashlib.md5(query.encode()).hexdigest()}"
        cached = r.get(cache_key)

        if cached:
            return json.loads(cached)
        return []

    except Exception as e:
        print(f"Redis检索失败: {e}")
        return []


def save_search_cache(query: str, results: list):
    """保存检索结果到缓存"""
    try:
        r = _get_redis()
        if r:
            cache_key = f"search_cache:{hashlib.md5(query.encode()).hexdigest()}"
            r.setex(cache_key, 3600, json.dumps(results))  # 缓存1小时
    except:
        pass