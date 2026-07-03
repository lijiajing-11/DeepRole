# ============================================
# hybrid_search.py - MySQL关键词检索
# 用途：从历史对话中检索相似问题
# 优势：复用之前的有效回答
# ============================================

import jieba
import pymysql

# MySQL数据库配置
MYSQL_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "root",
    "database": "rag_system",
    "charset": "utf8mb4"
}


def mysql_search(query: str, top_k: int = 10):
    """
    MySQL 关键词检索（LIKE模糊匹配）
    从历史对话中查找相似问题，复用之前的有效回答
    改进：使用jieba中文分词替代空格分词，提升中文检索效果
    """
    results = []
    try:
        conn = pymysql.connect(**MYSQL_CONFIG)
        cursor = conn.cursor()

        # jieba中文分词，过滤单字词和停用词，取前5个关键词
        keywords = [w for w in jieba.cut(query) if len(w) > 1][:5]

        for kw in keywords:
            # LIKE模糊匹配用户问题或AI回答
            cursor.execute(
                "SELECT message FROM chat_logs WHERE message LIKE %s OR response LIKE %s LIMIT %s",
                (f"%{kw}%", f"%{kw}%", top_k)
            )
            for row in cursor.fetchall():
                if row[0]:
                    results.append({
                        "text": row[0],
                        "score": 0.5,  # 固定分数，后续由RRF融合
                        "source": "mysql"
                    })
        conn.close()

        # 去重（相同内容只保留一条）
        seen = set()
        unique = []
        for r in results:
            if r["text"] not in seen:
                seen.add(r["text"])
                unique.append(r)
        return unique[:top_k]

    except Exception as e:
        print(f"MySQL检索失败: {e}")
        return []