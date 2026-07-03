# WSL版知识库导入（修复torch版本问题）
import os, sys, json, time
from pymilvus import connections, Collection, utility
from sentence_transformers import SentenceTransformer

BGE_MODEL_PATH = "/mnt/d/2309A nlp 上课软件/BGE-m3/bge-m3"
DOC_DIR = "/mnt/d/rag_roleplay_system/knowledge_docs"
MILVUS_HOST = "127.0.0.1"
MILVUS_PORT = "19530"

ROLE_MAP = {
    "civil": "律师", "tort": "律师", "code": "律师",
    "financial": "投资分析师", "report": "投资分析师",
    "milktea": "奶茶师", "recipe": "奶茶师",
    "disease": "心理医生", "guide": "心理医生",
}

def extract_text(filepath):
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
    return text.strip()

def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return [c for c in chunks if len(c) > 50]

def main():
    t0 = time.time()
    print("=" * 50)
    print("📥 WSL版知识库导入")
    print("=" * 50)

    print("\n🔗 连接Milvus...")
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
    print("✅ Milvus已连接")

    # 确保knowledge_base存在
    if not utility.has_collection("knowledge_base"):
        from pymilvus import FieldSchema, CollectionSchema, DataType
        fs = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="role_type", dtype=DataType.VARCHAR, max_length=20),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2000),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=1024),
        ]
        col = Collection("knowledge_base", CollectionSchema(fs))
        col.create_index("embedding", {"metric_type": "IP", "index_type": "IVF_FLAT", "params": {"nlist": 128}})
        print("✅ 创建knowledge_base集合")
    else:
        col = Collection("knowledge_base")
        # 先清空
        col.delete("id >= 0")
        col.flush()
        print("🗑️ 清空旧数据")

    col.load()
    print(f"🧠 加载BGE-M3模型...")
    model = SentenceTransformer(BGE_MODEL_PATH)
    print("✅ 模型加载完成")

    files = [f for f in os.listdir(DOC_DIR) if os.path.isfile(os.path.join(DOC_DIR, f))]
    total_chunks = 0

    for filename in files:
        filepath = os.path.join(DOC_DIR, filename)
        role_type = "虚拟朋友"
        fname_lower = filename.lower()
        for keyword, role in ROLE_MAP.items():
            if keyword.lower() in fname_lower:
                role_type = role
                break

        print(f"\n📄 {filename}  →  🎭 {role_type}")
        text = extract_text(filepath)
        print(f"   📝 {len(text)}字符")
        chunks = chunk_text(text)
        print(f"   ✂️ {len(chunks)}段")

        embeddings = model.encode(chunks, normalize_embeddings=True, show_progress_bar=True)
        data = []
        for i, chunk in enumerate(chunks):
            data.append({"role_type": role_type, "text": chunk[:2000], "embedding": embeddings[i].tolist()})

        bs = 100
        for i in range(0, len(data), bs):
            col.insert(data[i:i+bs])
        total_chunks += len(chunks)
        print(f"   ✅ 导入{len(chunks)}条")

    col.flush()
    t = time.time() - t0
    print("\n" + "=" * 50)
    print(f"🎉 导入完成！共{total_chunks}条知识，耗时{t:.1f}s")
    print(f"   Milvus总量: {col.num_entities}条")
    print("=" * 50)

if __name__ == "__main__":
    main()
