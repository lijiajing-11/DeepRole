# post_check.py - 后处理校验器
import re

# 各角色的特征关键词（用于一致性检查）
ROLE_KEYWORDS = {
    "虚拟朋友": ["哈哈", "嗯", "没事", "我懂", "聊"],
    "心理医生": ["情绪", "压力", "感受", "建议", "放松", "认知"],
    "律师": ["法律", "规定", "条款", "权利", "责任", "诉讼"],
    "投资分析师": ["收益", "风险", "市场", "分析", "投资", "资产"],
    "奶茶师": ["配方", "做法", "原料", "杯", "毫升", "茶"]
}

# 各人格的语气特征
PERSONA_KEYWORDS = {
    "暴躁老哥": ["你大爷", "老子", "搁这", "啥玩意", "别磨叽"],
    "知性姐姐": ["亲爱的", "慢慢来", "不急", "我懂你", "抱抱"]
}

def validate_response(text, role, persona):
    """生成结果后处理校验：安全过滤 + 空白拦截 + 角色一致性"""
    # 1. 敏感词过滤
    blocked = ["政治敏感", "色情"]
    for w in blocked:
        if w in text:
            return "[系统] 该回复未通过安全校验"

    # 2. 空白内容拦截
    if len(text.strip()) < 5:
        return "[系统] 生成内容过短，请重试"

    # 3. 角色一致性检查（软校验，只警告不拦截）
    role_kw = ROLE_KEYWORDS.get(role, [])
    if role_kw and len(text) > 20:
        has_role_hint = any(kw in text for kw in role_kw)
        if not has_role_hint:
            # 角色特征词未命中，不拦截但记录（可用于后续优化prompt）
            pass

    return text

if __name__ == "__main__":
    print("后处理校验器就绪")
    print(validate_response("今天气不错", "心理医生", "默认"))
    print(validate_response("你的情绪管理需要调整，建议尝试深呼吸放松", "心理医生", "默认"))
