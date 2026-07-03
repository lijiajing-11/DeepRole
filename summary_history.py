# summary_history.py - 对话摘要/压缩模块
# 策略：优先保留最近对话，对早期对话做关键信息提取

def summarize_history(history, max_len=200):
    """
    对话历史压缩
    策略：保留最近3轮完整对话 + 早期对话的关键信息摘要
    """
    if not history:
        return []

    history_str = str(history)

    # 如果总长度不超限，直接返回
    if len(history_str) < 50:
        return history

    # 取最近3轮对话（6条消息）完整保留
    recent = history[-6:] if len(history) > 6 else history

    # 对早期对话提取关键信息
    early = history[:-6] if len(history) > 6 else []
    if early:
        summaries = []
        for msg in early:
            content = msg.get("content", "")
            if len(content) > 80:
                summaries.append(content[:80] + "...")
            else:
                summaries.append(content)

        early_summary = " | ".join(sumaries)
        if len(early_summary) > max_len:
            early_summary = early_summary[:max_len] + "..."

        return [{"role": "system", "content": f"早期对话摘要：{early_summary}"}] + recent

    return recent

if __name__ == "__main__":
    print("对话摘要模块就绪")
    test_hist = [{"role": "user", "content": f"消息{i}"} for i in range(20)]
    result = summarize_history(test_hist)
    print(f"压缩后：{len(result)} 条（原 {len(test_hist)} 条）")
