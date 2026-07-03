# import_knowledge.py - 知识库导入工具
import os, json
from pymilvus import connections, Collection, utility
from sentence_transformers import SentenceTransformer

# ============ 配置 ============
BGE_MODEL_PATH = r"D:\2309A nlp 上课软件\BGE-m3\bge-m3"
MILVUS_HOST = "127.0.0.1"
MILVUS_PORT = "19530"
DOC_DIR = r"D:\rag_roleplay_system\knowledge_docs"

# 文件与角色映射（根据文件名关键词自动匹配）
ROLE_MAP = {
    # 法律相关
    "civil": "律师",
    "tort": "律师",
    "code": "律师",

    # 金融相关
    "financial": "投资分析师",
    "report": "投资分析师",

    # 奶茶相关
    "milktea": "奶茶师",
    "recipe": "奶茶师",

    # 医疗相关
    "disease": "心理医生",
    "guide": "心理医生",
}


def extract_text(filepath):
    """提取文件文本"""
    ext = os.path.splitext(filepath)[1].lower()
    text = ""

    if ext == ".txt":
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

    elif ext == ".pdf":
        import fitz
        doc = fitz.open(filepath)
        for page in doc:
            text += page.get_text()
        doc.close()

    elif ext in [".docx", ".doc"]:
        from docx import Document
        doc = Document(filepath)
        for para in doc.paragraphs:
            text += para.text + "\n"

    return text.strip()


def chunk_text(text, chunk_size=300, overlap=50):
    """将长文本切分成小块"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return [c for c in chunks if len(c) > 50]


def main():
    print("\n" + "=" * 50)
    print("📥 知识库导入工具")
    print("=" * 50)

    # 连接Milvus
    print("🔗 连接Milvus...")
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
    print("✅ Milvus已连接")

    # 加载BGE-M3
    print("🧠 加载BGE-M3模型...")
    model = SentenceTransformer(BGE_MODEL_PATH)
    print("✅ 模型加载完成")

    # 获取Collection
    col = Collection("knowledge_base")

    # 可选：先清空虚拟朋友的错误数据
    # col.delete(f"role_type == '虚拟朋友'")
    # col.flush()
    # print("🗑️ 已清空虚拟朋友的知识")

    # 遍历文件
    files = os.listdir(DOC_DIR)
    total_chunks = 0

    for filename in files:
        filepath = os.path.join(DOC_DIR, filename)
        if not os.path.isfile(filepath):
            continue

        # 匹配角色
        role_type = "虚拟朋友"
        filename_lower = filename.lower()
        for keyword, role in ROLE_MAP.items():
            if keyword.lower() in filename_lower:
                role_type = role
                break

        print(f"\n📄 处理: {filename}")
        print(f"   🎭 角色: {role_type}")

        # 提取文本
        text = extract_text(filepath)
        print(f"   📝 提取文本: {len(text)}字符")

        # 切分
        chunks = chunk_text(text)
        print(f"   ✂️ 切分为: {len(chunks)}段")

        # 向量化并导入
        embeddings = model.encode(chunks, normalize_embeddings=True, show_progress_bar=True)

        data = []
        for i, chunk in enumerate(chunks):
            data.append({
                "role_type": role_type,
                "text": chunk[:2000],
                "embedding": embeddings[i].tolist()
            })

        # 分批插入
        batch_size = 100
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]
            col.insert(batch)

        total_chunks += len(chunks)
        print(f"   ✅ 已导入{len(chunks)}条")

    col.flush()
    print("\n" + "=" * 50)
    print(f"🎉 导入完成！共{total_chunks}条知识")
    print(f"   Milvus总量: {col.num_entities}条")
    print("=" * 50)


if __name__ == "__main__":
    main()