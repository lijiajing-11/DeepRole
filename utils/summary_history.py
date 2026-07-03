# summary_history.py - 对话摘要器
def summarize_history(history, max_len=200):
    """长对话压缩为摘要，节省Token消耗"""
    if not history or len(str(history)) < 500:
        return history
    return str(history)[:max_len] + "..."

if __name__ == "__main__":
    print("对话摘要模块就绪")
