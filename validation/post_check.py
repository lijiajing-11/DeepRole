# post_check.py - 后处理校验器
import re

def validate_response(text, role, persona):
    """生成结果后处理校验"""
    blocked = ["政治敏感", "色情"]
    for w in blocked:
        if w in text:
            return "[系统] 该回复未通过安全校验"
    if len(text.strip()) < 5:
        return "[系统] 生成内容过短，请重试"
    return text

if __name__ == "__main__":
    print("后处理校验器就绪")
