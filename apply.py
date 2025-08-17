from fastembed import TextEmbedding
import numpy as np

# 1) 加载小模型（首跑会自动下载到缓存，约 90MB）
embedder = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")

# 2) 编码文本列表 -> numpy 向量
texts = [
    "在HFSS中建立矩形贴片天线并设置端口与激励",
    "Create a patch antenna model in HFSS and set wave ports"
]
vecs = np.vstack(list(embedder.embed(texts))).astype("float32")
vecs /= (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)  # 归一化

# 3) 计算相似度（内积≈cosine）
sims = vecs @ vecs.T
print(sims)
