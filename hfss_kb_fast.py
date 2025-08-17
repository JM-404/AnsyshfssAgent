import os, re, json, uuid, time, argparse
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from fastembed import TextEmbedding
from openai import OpenAI

def read_text(p: Path) -> str:
    t = p.read_text(encoding="utf-8", errors="ignore")
    t = t.replace("\r\n","\n").replace("\r","\n")
    t = re.sub(r"[ \t]+"," ", t)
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

def topk(db_vecs: np.ndarray, qvec: np.ndarray, k=6):
    sims = db_vecs @ qvec.reshape(-1,1)
    idx = np.argpartition(-sims.squeeze(1), kth=min(k-1, sims.shape[0]-1))[:k]
    idx = idx[np.argsort(-sims[idx].squeeze(1))]
    return idx

def embed_texts(texts: List[str], model_name="BAAI/bge-small-zh-v1.5") -> np.ndarray:
    e = TextEmbedding(model_name=model_name)
    X = np.vstack(list(e.embed(texts))).astype("float32")
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X

def deepseek(messages, model="deepseek-chat", base_url="https://api.deepseek.com", temperature=0.2):
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key: raise RuntimeError("请先 export DEEPSEEK_API_KEY=你的key")
    client = OpenAI(api_key=key, base_url=base_url)
    resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature)
    return resp.choices[0].message.content

def build_messages(question: str, ctxs: List[Dict]):
    ctx_txt = ""
    for i,c in enumerate(ctxs,1):
        ctx_txt += f"[{i}] ({c['source']}:{c['start']}-{c['end']})\n{c['text']}\n\n"
    sys = "你是资深 HFSS/Python 自动化工程师。严格依据“知识片段”生成可运行代码；若信息缺失，请标注你的假设。输出：1) 完整Python代码；2) 末尾列出引用片段编号。"
    usr = f"用户问题：{question}\n\n—— 知识片段（最高优先级）——\n{ctx_txt}\n—— 生成要求 ——\n- 代码含必要 import/参数/注释；路径用占位符；API 名称与参数次序与片段一致。\n"
    return [{"role":"system","content":sys},{"role":"user","content":usr}]

def cmd_ingest(args):
    ip = Path(args.input).expanduser().resolve()
    if not ip.exists(): raise FileNotFoundError(f"找不到文件：{ip}")
    text = read_text(ip)
    pieces = split_chunks(text, max_chars=args.max_chars, overlap=args.overlap)
    chunks = [{"id":str(uuid.uuid4()),"source":ip.name,"start":s,"end":e,"text":t} for (t,s,e) in pieces]
    embs = embed_texts([c["text"] for c in chunks], model_name=args.embed_local)
    meta = {"created_at": int(time.time()), "embed_mode":"local", "embed_local":args.embed_local, "num_chunks": len(chunks), "dim": int(embs.shape[1])}
    save_store(Path(args.store), embs, chunks, meta)
    print(f"OK: {args.store} 构建完成；chunks={len(chunks)} dim={embs.shape[1]}")

def cmd_ask(args):
    store = Path(args.store).expanduser().resolve()
    db, chunks, meta = load_store(store)
    qv = embed_texts([args.question], model_name=meta.get("embed_local","BAAI/bge-small-zh-v1.5"))[0]
    ids = topk(db, qv, k=args.top_k)
    ctxs = [chunks[int(i)] for i in ids]
    out = deepseek(build_messages(args.question, ctxs), model=args.model, base_url=args.base_url, temperature=args.temperature)
    print("\n==== DeepSeek 回答 ====\n")
    print(out)
    print("\n==== 引用片段 ====\n")
    for i,c in enumerate(ctxs,1): print(f"[{i}] {c['source']}:{c['start']}-{c['end']}")

def main():
    ap = argparse.ArgumentParser("FastEmbed + RAG + DeepSeek")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("ingest")
    p1.add_argument("--input", required=True)
    p1.add_argument("--store", default="./hfss_kb_fast")
    p1.add_argument("--embed_local", default="BAAI/bge-small-zh-v1.5")
    p1.add_argument("--max_chars", type=int, default=800)
    p1.add_argument("--overlap", type=int, default=120)
    p1.set_defaults(func=cmd_ingest)
    p2 = sub.add_parser("ask")
    p2.add_argument("--store", default="./hfss_kb_fast")
    p2.add_argument("--question", required=True)
    p2.add_argument("--top_k", type=int, default=6)
    p2.add_argument("--model", default="deepseek-chat")
    p2.add_argument("--base_url", default="https://api.deepseek.com")
    p2.add_argument("--temperature", type=float, default=0.2)
    p2.set_defaults(func=cmd_ask)
    args = ap.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()