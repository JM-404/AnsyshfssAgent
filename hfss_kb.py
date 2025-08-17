#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, json, uuid, time, argparse
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from tqdm import tqdm

# --- 选用轻量嵌入：FastEmbed（默认中文小模型） ---
from fastembed import TextEmbedding

# --- DeepSeek：OpenAI 兼容 Chat API ---
from openai import OpenAI

def read_text(fp: Path) -> str:
    t = fp.read_text(encoding="utf-8", errors="ignore")
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()

def split_chunks(text: str, max_chars=800, overlap=120) -> List[Tuple[str,int,int]]:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur, cur_start, pos = [], "", 0, 0
    for p in paras:
        if not cur: cur_start = pos
        if len(cur)+len(p)+2 <= max_chars:
            cur = (cur+"\n\n"+p) if cur else p
        else:
            if cur:
                chunks.append((cur, cur_start, cur_start+len(cur)))
                carry = cur[-overlap:] if overlap and len(cur)>overlap else ""
                cur = (carry+"\n\n"+p).strip() if carry else p
                cur_start = (cur_start + len(cur) - len(p)) if carry else pos
            else:
                s=0
                while s < len(p):
                    e=min(s+max_chars, len(p))
                    chunks.append((p[s:e], pos+s, pos+e))
                    s = max(s+max_chars-overlap, e)
        pos += len(p)+2
    if cur: chunks.append((cur, cur_start, cur_start+len(cur)))
    return chunks

# ---------- 嵌入后端（local=FastEmbed / api=OpenAI兼容） ----------
class Embedder:
    def __init__(self, mode="local", model_local="BAAI/bge-small-zh-v1.5",
                 api_base=None, api_key=None, api_model="text-embedding-3-small"):
        self.mode = mode
        if mode == "local":
            self.fe = TextEmbedding(model_name=model_local)
        else:
            self.client = OpenAI(api_key=api_key, base_url=api_base)
            self.api_model = api_model

    def embed(self, texts: List[str]) -> np.ndarray:
        if self.mode == "local":
            vecs = list(self.fe.embed(texts))
        else:
            # OpenAI 兼容 embeddings 接口
            resp = self.client.embeddings.create(model=self.api_model, input=texts)
            vecs = [np.array(d.embedding, dtype="float32") for d in resp.data]
        X = np.vstack(vecs).astype("float32")
        # 归一化，便于用内积≈cos相似度
        X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        return X

# ---------- 简易持久化（纯 numpy / json，不依赖 faiss） ----------
def save_store(store: Path, embs: np.ndarray, chunks: List[Dict], meta: Dict):
    store.mkdir(parents=True, exist_ok=True)
    np.save(store/"embeddings.npy", embs)
    with (store/"chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks: f.write(json.dumps(c, ensure_ascii=False)+"\n")
    (store/"meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

def load_store(store: Path):
    embs = np.load(store/"embeddings.npy")
    chunks = [json.loads(l) for l in (store/"chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    meta = json.loads((store/"meta.json").read_text(encoding="utf-8"))
    return embs, chunks, meta

def topk_search(db_vecs: np.ndarray, qvec: np.ndarray, k=6) -> np.ndarray:
    # db_vecs, qvec 均应为 L2 归一化；用内积取 topk
    sims = db_vecs @ qvec.reshape(-1,1)
    idx = np.argpartition(-sims.squeeze(1), kth=min(k-1, sims.shape[0]-1))[:k]
    # 排序
    idx = idx[np.argsort(-sims[idx].squeeze(1))]
    return idx

def build_messages(question: str, ctxs: List[Dict]) -> List[Dict]:
    ctx_text = ""
    for i,c in enumerate(ctxs,1):
        ctx_text += f"[{i}] ({c['source']}:{c['start']}-{c['end']})\n{c['text']}\n\n"
    system = ("你是资深 HFSS/Python 自动化工程师。严格依据“知识片段”生成**可运行**代码；"
              "若信息缺失，请标注你的假设。输出：1) 完整Python代码；2) 末尾列出引用片段编号。")
    user = (f"用户问题：{question}\n\n"
            f"——— 知识片段（最高优先级）———\n{ctx_text}"
            "——— 生成要求 ——\n"
            "- 代码含必要 import/参数/注释；路径用占位符；API 名称/参数次序与片段一致。\n")
    return [{"role":"system","content":system},{"role":"user","content":user}]

def deepseek_chat(messages: List[Dict], model="deepseek-chat", base_url="https://api.deepseek.com",
                  api_key=None, temperature=0.2) -> str:
    key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not key: raise RuntimeError("未找到 DEEPSEEK_API_KEY 环境变量。")
    client = OpenAI(api_key=key, base_url=base_url)
    resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature, stream=False)
    return resp.choices[0].message.content

# ---------------- CLI ----------------
def do_ingest(args):
    ip = Path(args.input).expanduser().resolve()
    assert ip.exists(), f"找不到文件：{ip}"
    text = read_text(ip)
    pieces = split_chunks(text, max_chars=args.max_chars, overlap=args.overlap)

    chunks = [{"id":str(uuid.uuid4()),"source":ip.name,"start":s,"end":e,"text":t} for (t,s,e) in pieces]

    # 默认本地小模型；若指定 --embed_mode api 则走 OpenAI 兼容 embeddings（无需下载）
    if args.embed_mode == "api":
        embedder = Embedder(mode="api",
                            api_base=args.embed_api_base,
                            api_key=os.getenv(args.embed_api_key_env),
                            api_model=args.embed_api_model)
    else:
        embedder = Embedder(mode="local", model_local=args.embed_local)

    texts = [c["text"] for c in chunks]
    embs_list = []
    for i in tqdm(range(0, len(texts), args.batch)):
        embs_list.append(embedder.embed(texts[i:i+args.batch]))
    embs = np.vstack(embs_list)

    safe_build_args = {
        k: (str(v) if hasattr(v, "__fspath__") else v)  # 把 Path 也转成 str
        for k, v in vars(args).items()
        if k != "func" and not callable(v)
    }

    meta = {
        "created_at": int(time.time()),
        "embed_mode": args.embed_mode,
        "embed_local": args.embed_local,
        "embed_api_model": args.embed_api_model,
        "num_chunks": len(chunks),
        "dim": int(embs.shape[1]),
        "build_args": safe_build_args,
    }
    save_store(Path(args.store), embs, chunks, meta)
    print(f"✅ 构建完成：{args.store} | 向量数={len(chunks)} 维度={embs.shape[1]}")

def do_ask(args):
    store = Path(args.store).expanduser().resolve()
    db_vecs, chunks, meta = load_store(store)

    # 为了稳定，用和构建时同样的嵌入方式对查询编码
    if meta["embed_mode"] == "api":
        embedder = Embedder(mode="api",
                            api_base=args.embed_api_base,
                            api_key=os.getenv(args.embed_api_key_env),
                            api_model=meta.get("embed_api_model","text-embedding-3-small"))
    else:
        embedder = Embedder(mode="local", model_local=meta.get("embed_local","BAAI/bge-small-zh-v1.5"))

    qvec = embedder.embed([args.question])[0]
    idx = topk_search(db_vecs, qvec, k=args.top_k)
    ctxs = [chunks[int(i)] for i in idx]

    messages = build_messages(args.question, ctxs)
    out = deepseek_chat(messages, model=args.model, base_url=args.base_url,
                        api_key=os.getenv("DEEPSEEK_API_KEY"), temperature=args.temperature)

    print("\n======== DeepSeek 回答 ========\n")
    print(out)
    print("\n======== 引用片段 ========\n")
    for i, c in enumerate(ctxs, 1):
        print(f"[{i}] {c['source']}:{c['start']}-{c['end']}")

def main():
    ap = argparse.ArgumentParser("轻量RAG（FastEmbed/小模型/可选API嵌入）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("ingest", help="构建向量库")
    p1.add_argument("--input", required=True)
    p1.add_argument("--store", default="./hfss_kb_fast")
    p1.add_argument("--max_chars", type=int, default=800)
    p1.add_argument("--overlap", type=int, default=120)
    p1.add_argument("--batch", type=int, default=64)
    # 嵌入后端配置
    p1.add_argument("--embed_mode", choices=["local","api"], default="local")
    p1.add_argument("--embed_local", default="BAAI/bge-small-zh-v1.5")
    p1.add_argument("--embed_api_base", default=os.getenv("OPENAI_BASE_URL","https://api.openai.com/v1"))
    p1.add_argument("--embed_api_key_env", default="OPENAI_API_KEY")  # 也可换为 DASHSCOPE_API_KEY
    p1.add_argument("--embed_api_model", default="text-embedding-3-small")
    p1.set_defaults(func=do_ingest)

    p2 = sub.add_parser("ask", help="召回片段 + DeepSeek 代码生成")
    p2.add_argument("--store", default="./hfss_kb_fast")
    p2.add_argument("--question", required=True)
    p2.add_argument("--top_k", type=int, default=6)
    p2.add_argument("--model", default="deepseek-chat")
    p2.add_argument("--base_url", default="https://api.deepseek.com")
    p2.add_argument("--temperature", type=float, default=0.2)
    # 仅用于在 embed_mode=api 时编码查询
    p2.add_argument("--embed_api_base", default=os.getenv("OPENAI_BASE_URL","https://api.openai.com/v1"))
    p2.add_argument("--embed_api_key_env", default="OPENAI_API_KEY")
    p2.set_defaults(func=do_ask)

    args = ap.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
