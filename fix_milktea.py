# fix_milktea.py - 导入奶茶知识到奶茶师角色
from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer

connections.connect(host='192.168.159.129', port='19530')
col = Collection('knowledge_base')
model = SentenceTransformer(r'D:\2309A nlp 上课软件\BGE-m3\bge-m3')

with open(r'D:\rag_roleplay_system\knowledge_docs\奶茶配方大全.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chunks = []
for i in range(0, len(text), 250):
    c = text[i:i+300]
    if len(c) > 50:
        chunks.append(c)

print(f'切分为 {len(chunks)} 段')

embs = model.encode(chunks, normalize_embeddings=True, show_progress_bar=True)

data = []
for i, c in enumerate(chunks):
    data.append({'role_type': '奶茶师', 'text': c[:2000], 'embedding': embs[i].tolist()})

col.insert(data)
col.flush()
print(f'✅ 已导入 {len(data)} 条奶茶师知识')
print(f'Milvus 总量: {col.num_entities}')











































