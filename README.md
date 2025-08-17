# AnsyshfssAgent

> AI 辅助的 **Ansys HFSS 自主优化仿真 Agent**。
>
> 前端用大语言模型（DeepSeek），将自然语言需求 → Python 自动化脚本；
> 通过本地/云执行器调起 HFSS（计划使用 MCP 协议串联执行）；
> 读取仿真结果并闭环优化直到满足指标。

---

## ✨ 功能概览

* **自然语言 → 可运行代码**：RAG 检索 `api_info.txt`（HFSS API 说明/示例）增强代码生成的准确性。
* **两种向量化模式**：

  * 本地 **FastEmbed** 小模型（默认，离线、下载≈90MB）。
  * API 嵌入（可选，零下载）。
* **DeepSeek 代码生成**：OpenAI 兼容接口 `https://api.deepseek.com`。
* **可扩展闭环**：后续接入 HFSS 批量仿真与参数优化（PyAEDT/MCP）。

---

## 📁 项目结构（建议）

```
AnsyshfssAgent/
├─ api_info.txt                 # 你的 HFSS API 资料/说明（RAG 知识源）
├─ hfss_kb_fast.py              # 轻量 RAG + DeepSeek 脚本（默认用 FastEmbed）
├─ hfss_kb.py                   # FAISS 版（可选，大模型嵌入）
├─ hfss_kb_fast/                # 构建后的本地向量库（自动生成）
└─ README.md
```

---

## ✅ 快速开始（macOS / Linux / zsh）

> 建议 Python 3.10–3.12。已在 3.13 上可运行，但部分生态仍在跟进，若遇到兼容问题请降低版本。

```bash
# 进入你的项目目录
cd ~/PycharmProjects/AnsyshfssAgent

# 1) 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 2) 安装最小依赖
pip install fastembed numpy openai==1.* tqdm

# 3) 构建向量库（把 api_info.txt 切块→向量化→保存到 ./hfss_kb_fast）
python hfss_kb_fast.py ingest --input api_info.txt --store ./hfss_kb_fast

# 4) 调用 DeepSeek 生成代码（需要 DEEPSEEK_API_KEY）
export DEEPSEEK_API_KEY=你的key
python hfss_kb_fast.py ask \
  --store ./hfss_kb_fast \
  --question "用 Python 在 HFSS 中创建矩形贴片天线模型，端口命名符合规范，目标 S11<-10dB，输出扫频脚本"
```

**运行成功后**，终端会打印：

* DeepSeek 的回答（含可运行的 Python 代码）；
* 被引用的知识片段编号（来自 `api_info.txt`）。

---

## 🧠 RAG/嵌入模式说明

### 模式 A：本地 FastEmbed（默认）

* 模型：`BAAI/bge-small-zh-v1.5`（≈90MB）。
* 首次运行会缓存到本地（`~/.cache/...`），之后离线可用。
* 适合中文文档/接口说明。

### 模式 B：API 嵌入（零下载，可选）

不想下载模型时，可以用任意 OpenAI 兼容的嵌入接口：

```bash
export OPENAI_API_KEY=你的key
python hfss_kb_fast.py ingest \
  --input api_info.txt \
  --store ./hfss_kb_fast_api \
  --embed_mode api \
  --embed_api_base https://api.openai.com/v1 \
  --embed_api_model text-embedding-3-small
```

> 之后 `ask` 时 `--store` 传对应目录即可。

---

## 🔧 DeepSeek 调用

* Base URL：`https://api.deepseek.com`
* 环境变量：`DEEPSEEK_API_KEY`
* 模型：`deepseek-chat`（默认）或 `deepseek-reasoner`（可换）。

示例：

```bash
export DEEPSEEK_API_KEY=你的key
python hfss_kb_fast.py ask --store ./hfss_kb_fast --question "……"
```

---

## 🛠️（计划）执行器与闭环优化

> 以下为下一阶段的对接建议，按需逐步实现：

1. **脚本执行**（二选一或同时支持）

   * **MCP Runner**：实现一个 MCP 工具，接受模型生成的 Python/HFSS 自动化脚本，落盘到 `scripts/` 并在受控环境执行，回传日志/结果路径。
   * **PyAEDT Runner**：使用官方 `pyaedt`（CPython 接口）操作 AEDT/HFSS 建模、扫频、导出 S 参数。
2. **结果解析**

   * 解析 Touchstone（`.sNp`）或表格输出，提取目标指标（如 `min(S11)`、带宽等）。
3. **策略迭代**

   * 采用简单的参数搜索（网格/贝叶斯优化）或由 LLM 基于结果调整参数，形成 *Generate → Run → Evaluate → Refine* 闭环。

> 需要在本地装有 **Ansys Electronics Desktop (AEDT/HFSS)** 且具备合法许可证。

---

## ⚙️ 配置与环境变量

* `DEEPSEEK_API_KEY`：DeepSeek 的 API key（必需，用于代码生成）。
* `OPENAI_API_KEY`：仅在使用 API 嵌入模式时需要。
* `OPENAI_BASE_URL`：可选，若走非默认的 OpenAI 兼容地址。

建议新增 `.env`（或按照 `.env.example`）并在 IDE 里自动加载。

---

## 🧩 常见问题（Troubleshooting）

**Q1：zsh 提示 `command not found: #`？**
A：zsh 默认不把 `#` 视为交互式注释。终端不要粘贴以 `#` 开头的行，或者先执行 `set -o interactivecomments`。

**Q2：`api_info.txt` 找不到？**
A：保证文件与脚本在同一目录，或传入绝对路径：`--input /abs/path/to/api_info.txt`。

**Q3：`TypeError: Object of type function is not JSON serializable`？**
A：如果你使用的是 `hfss_kb.py`（FAISS 版），请更新到修复版或在写 `meta.json` 时使用 `default=str`，或过滤 `args.func`。

**Q4：FastEmbed 下载慢/卡住？**

* 多试几次（FastEmbed 会在多个镜像间回退）。
* 确认网络/代理，或提前触发下载：

  ```bash
  python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-zh-v1.5')"
  ```
* 清理缓存后重下：`rm -rf ~/.cache/fastembed ~/.cache/huggingface`。
* 紧急绕过：改用 **API 嵌入**（零下载），见上文“模式 B”。

**Q5：Python 3.13 不兼容？**
A：若遇到三方库兼容性问题，建议用 3.10–3.12 版本新建虚拟环境再试。

---

## 🗂️ 脚本参考

### `hfss_kb_fast.py`

* `ingest`：

  * 切块：`max_chars=800, overlap=120`（可调）。
  * 嵌入：FastEmbed `BAAI/bge-small-zh-v1.5`（本地）或 API 嵌入。
  * 持久化：`store/embeddings.npy`、`store/chunks.jsonl`、`store/meta.json`。
* `ask`：

  * 同模型编码查询 → Top-K 相似度检索。
  * 构造 RAG 提示词 → DeepSeek 生成可运行代码。

### `hfss_kb.py`（可选）

* 使用 `FlagEmbedding + FAISS`，适合更高质量/更大文本，但初次下载较慢（GB 级）。

---

## 🛣️ Roadmap

* [ ] MCP 工具对接（安全执行、超时/资源配额控制）。
* [ ] PyAEDT 批量仿真与参数优化示例（矩形贴片天线 S11 目标）。
* [ ] 结果可视化（频响曲线、带宽指标、对比报告）。
* [ ] 前端最小界面（输入需求 → 展示代码/结果/可视化 → 允许二次迭代）。
* [ ] 多文档知识库与增量更新（监控 `api_info.txt` 变更自动重建）。

---

## 📜 许可证

默认 MIT（可按需修改为与你团队一致的许可证）。

---

## 🙌 Acknowledgements

* BAAI **bge-small-zh-v1.5**（FastEmbed 生态）。
* DeepSeek（OpenAI 兼容 Chat API）。
* Ansys AEDT/HFSS & PyAEDT（后端自动化）。
# AnsyshfssAgent
