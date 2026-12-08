# -*- coding: utf-8 -*-
"""
意境搜诗：输入一句现代白话，按语义（意境/情感）找出最贴近的诗词。

用法：
  python search.py "最近有点迷茫，看不清前路"
  python search.py "..." --top 10
  python search.py "..." --llm                 # 先用 Ollama 本地大模型把白话转成古典意境描述再检索（效果更好）
  python search.py "..." --rerank              # 用 bge-reranker 对候选精排（首次需额外下载约 2GB 模型）

依赖：build_index.py 生成的 index/ 目录、poetry.db；
LLM 改写需先 `ollama pull qwen3:8b` 并保持 ollama 运行。
"""
import argparse
import json
import os
import re
import sqlite3
import time
import urllib.request

import numpy as np

# BGE 中文 v1.5 官方建议：短查询前加此指令，可显著提升检索效果。
# 注意：bge-m3 官方明确不需要指令前缀，硬套反而伤害效果，故按模型条件使用。
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def needs_instruction(model_name):
    """BGE zh-v1.5 系列需要查询指令；bge-m3 等其余模型不需要"""
    return "zh-v1.5" in (model_name or "")


# ── 查询编码：local / remote 双模式（embedding_config.json 配置驱动）──
ECFG_FILE = 'embedding_config.json'
_ef_cache = {'model': None}


def load_embed_config():
    try:
        return json.load(open(ECFG_FILE, encoding='utf-8'))
    except (OSError, ValueError):
        return {'provider': 'local', 'local': {'model_path': 'models/bge-m3'}}


def encode_remote(text, rcfg):
    """远端 embedding（OpenAI 兼容 /embeddings 接口），返回归一化向量 list"""
    import time as _t
    body = {"model": rcfg['model'], "input": [text], "encoding_format": "float"}
    last = None
    for i in range(3):
        req = urllib.request.Request(
            rcfg['api_base'].rstrip('/') + '/embeddings',
            data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json',
                     'Authorization': f"Bearer {rcfg['api_key']}"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                d = json.loads(resp.read())
            vec = d['data'][0]['embedding']
            norm = sum(x * x for x in vec) ** 0.5
            return [x / norm for x in vec]
        except Exception as e:
            last = e
            if i + 1 < 3:
                _t.sleep(2)
    raise RuntimeError(f'远端 embedding 失败（{rcfg.get("provider_id")}）: {last}')


def encode_query_model(model_name, text, use_instruction=None, embed_cfg=None):
    """按配置分发：provider=remote 走远端 API；否则本地 SentenceTransformer"""
    cfg = embed_cfg if embed_cfg is not None else load_embed_config()
    if cfg.get('provider') == 'remote':
        return encode_remote(text, cfg['remote'])
    # 本地模式（原逻辑）
    if use_instruction is None:
        use_instruction = needs_instruction(model_name)
    if use_instruction:
        text = QUERY_INSTRUCTION + text
    if _ef_cache['model'] is None or _ef_cache['model'][0] != model_name:
        from sentence_transformers import SentenceTransformer
        _ef_cache['model'] = (model_name, SentenceTransformer(model_name))
    v = _ef_cache['model'][1].encode([text], normalize_embeddings=True,
                                     convert_to_numpy=True)[0]
    return v.astype(np.float32)


def encode_query_fallback(text, model_name, embed_cfg):
    """remote 失败时的本地兜底（本地模型可用才成功）"""
    if use_instruction := needs_instruction(model_name):
        text = QUERY_INSTRUCTION + text
    if _ef_cache['model'] is None or _ef_cache['model'][0] != model_name:
        from sentence_transformers import SentenceTransformer
        _ef_cache['model'] = (model_name, SentenceTransformer(model_name))
    return _ef_cache['model'][1].encode([text], normalize_embeddings=True,
                                        convert_to_numpy=True)[0].astype(np.float32)

REWRITE_PROMPT = (
    "你是诗词检索助手。用户会用现代白话描述自己的处境或心情，"
    "请把它转化为适合在古典诗词库中做语义检索的查询描述。要求：\n"
    "1. 概括核心情感（如：失意、落寞、怀才不遇、羁旅孤寂）；\n"
    "2. 点出古典诗词中表达这种心境的典型意象（如：秋风、孤灯、寒江、白发、浊酒）；\n"
    "3. 最后用一段30~60字的古典意境描述收尾，不要出现任何现代词汇。\n"
    "注意：若用户提到节气、时令或节日（如立冬、中秋、岁暮），"
    "须保留时间词本身，并同时写出该时令的典型物候意象（正反两面都要："
    "如立冬既有朔风寒霜，也有傲霜之菊、橙黄橘绿、小阳春），"
    "不要把时令单一化为悲秋伤冬；"
    "若用户只提到时令而未表达个人情绪，则以物候意象为主，不要代拟愁绪；\n"
    "只输出这段检索文本，不要解释。\n"
    "用户输入：{q}"
)


def load_index(index_dir):
    vectors = np.load(f"{index_dir}/vectors.npy", mmap_mode="r")
    metas = []
    with open(f"{index_dir}/chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line))
    with open(f"{index_dir}/meta.json", encoding="utf-8") as f:
        info = json.load(f)
    print(f"索引：{info['num_vectors']} 条向量（{info['num_poems']} 首诗），模型 {info['model']}")
    return vectors, metas, info


def encode_query(model_name, text, use_instruction=None):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    if use_instruction is None:
        use_instruction = needs_instruction(model_name)
    if use_instruction:
        text = QUERY_INSTRUCTION + text
    v = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    return v.astype(np.float32)


def ollama_rewrite(query, model="qwen3:8b"):
    """用本地 Ollama 大模型改写查询（弥合古今语域差异）"""
    prompt = REWRITE_PROMPT.format(q=query)
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.2},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    text = data["message"]["content"].strip()
    print(f"\n[LLM 改写 → {model}]\n{text}\n")
    return text


def api_rewrite(query, base_url, api_key, model, attempts=3):
    """用 OpenAI 兼容的在线大模型改写查询（智谱/DeepSeek/通义/SiliconFlow 等均适用）
    免费档服务延迟方差大，思考型模型改写常需 30-60s，超时放宽并多重试"""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": REWRITE_PROMPT.format(q=query)}],
        "temperature": 0.2,
        "stream": False,
    }
    data = None
    last_err = Exception("未知错误")
    for i in range(attempts):
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
            break
        except Exception as e:
            last_err = e
            if i + 1 >= attempts:
                break
            # 免费档限流按分钟窗口计，立刻重试必然再撞；退避到下一窗口
            time.sleep(20 if "429" in str(e) else 1)
    if data is None:
        raise last_err
    msg = data["choices"][0]["message"]
    # sensenova 思考型把思考段放 reasoning 字段，content 可能缺失；逐级兜底
    text = (msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if not text:
        raise ValueError("模型未返回正文（finish_reason=%s）" % data["choices"][0].get("finish_reason"))
    # 兼容 qwen3 / deepseek-r1 等思考型模型：去掉思考段
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    print(f"\n[LLM 改写 → {model}]\n{text}\n")
    return text


def rewrite_query(query, llm):
    """按配置选择改写后端：llm 为 None/空 → 原样返回；含 api 配置 → 在线；否则 Ollama"""
    if not llm:
        return None
    if llm.get("api_base") and llm.get("api_key") and llm.get("model"):
        return api_rewrite(query, llm["api_base"], llm["api_key"], llm["model"])
    return ollama_rewrite(query, llm.get("model") or "qwen3:8b")


def fetch_poems(db_path, poem_ids):
    con = sqlite3.connect(db_path)
    marks = ",".join("?" * len(poem_ids))
    rows = con.execute(
        f"SELECT id, title, content FROM poems_zh_hans WHERE id IN ({marks})",
        list(poem_ids),
    ).fetchall()
    con.close()
    return {r[0]: (r[1], r[2]) for r in rows}


def display(meta, content, score):
    try:
        lines = json.loads(content)
        if not isinstance(lines, list):
            raise ValueError
        body = "\n".join(str(x) for x in lines)
    except (ValueError, TypeError):
        body = content
    print(f"\n{'─' * 56}")
    print(f"{meta['ptype']} | {meta['dynasty']}·{meta['author']} 《{meta['title']}》  相似度 {score:.4f}")
    print(body)


def load_tiers(db_path):
    """读 tier 列（poem_id → tier），无 tier 列时返回 None"""
    try:
        con = sqlite3.connect(db_path)
        rows = con.execute("SELECT id, tier FROM poems_zh_hans WHERE tier IS NOT NULL").fetchall()
        con.close()
        if not rows:
            return None
        max_id = max(r[0] for r in rows)
        tiers = np.zeros(max_id + 1, dtype=np.float32)
        for pid, t in rows:
            tiers[pid] = t
        return tiers
    except sqlite3.Error:
        return None


def chunk_tiers_for(metas, tiers):
    """把 poem 级 tier 对齐到 chunk 顺序"""
    if tiers is None:
        return None
    return np.array([tiers[m["poem_id"]] if m["poem_id"] < len(tiers) else 0.0
                     for m in metas], dtype=np.float32)


def fts_quote_ids(db_path, query, min_len=4):
    """精确引句检测：FTS5 trigram 短语匹配，返回原文命中 query 的 poem_id 集合。
    稠密向量对"逐字引用"有盲区（整段语义稀释原句），用词面精确匹配补位。"""
    q = (query or '').strip()
    if len(q) < min_len:
        return set()
    candidates = [q]
    if re.search(r'[，。！？；、,!?;]', q):
        candidates += [seg for seg in re.split(r'[，。！？；、,!?;]', q)
                       if len(seg) >= min_len]
    ids = set()
    try:
        con = sqlite3.connect(db_path)
        for cand in candidates:
            safe = cand.replace('"', '""')
            try:
                rows = con.execute(
                    "SELECT rowid FROM poems_fts WHERE poems_fts MATCH ? LIMIT 50",
                    (f'"{safe}"',)).fetchall()
                ids.update(r[0] for r in rows)
            except sqlite3.OperationalError:
                pass
        con.close()
    except sqlite3.Error:
        return set()
    return ids


# 读心门控（客观词判定）：查询整体由节气/节日/季节/时间/物象词构成时
# 无情绪可读，直接检索；其余一律读心。客观词表是封闭集合，情绪词不可枚举。
# 注意与 Worker 端 index.js 的 OBJECTIVE_TERMS / isObjectiveQuery 保持同步。
OBJECTIVE_TERMS = (
    # 二十四节气
    '立春', '雨水', '惊蛰', '春分', '清明', '谷雨', '立夏', '小满', '芒种',
    '夏至', '小暑', '大暑', '立秋', '处暑', '白露', '秋分', '寒露', '霜降',
    '立冬', '小雪', '大雪', '冬至', '小寒', '大寒',
    # 节日
    '春节', '除夕', '过年', '元宵', '端午', '七夕', '中秋', '重阳', '腊八', '元旦',
    '新年', '岁暮', '岁末', '岁首', '残冬',
    # 季节与其阶段
    '春', '夏', '秋', '冬', '春天', '夏天', '秋天', '冬天', '春日', '夏日',
    '秋日', '冬日', '初春', '仲春', '暮春', '初夏', '盛夏', '深秋', '晚秋',
    '初冬', '隆冬', '寒冬', '阳春',
    # 月份与时间
    '正月', '腊月', '三月', '五月', '七月', '九月', '十月', '十一月', '十二月',
    '今日', '今天', '今晨', '今夜', '今朝', '昨夜', '昨天', '明日', '明朝',
    '清晨', '黄昏', '傍晚', '午夜', '深夜', '拂晓', '黎明',
    # 天象物象与其动作
    '月', '月夜', '明月', '月光', '月色', '雪', '下雪', '初雪', '瑞雪', '落雪',
    '雪景', '雨', '下雨', '风', '起风', '刮风', '霜', '露', '雷', '虹', '云',
    '星', '星空', '梅', '梅花', '腊梅', '兰', '兰花', '竹', '菊',
    '菊花', '柳', '柳絮', '松', '荷', '荷花', '莲', '莲花', '桃花', '梨花',
    '杏花', '桂花', '枫', '枫叶', '梧桐', '落叶', '残荷', '雁', '大雁', '燕',
    '燕子', '蝉', '喜鹊', '乌鸦', '鹤', '白鹭', '鸥', '山', '江', '河', '湖',
    '海', '溪', '泉', '桥', '船', '舟', '帆', '灯', '灯火', '酒', '茶', '剑',
    '琴', '棋', '书', '画', '景',
    '厨房', '灶', '炊烟', '烟火', '庭院', '屋', '茅屋', '门', '窗', '帘',
)
STOP_CHARS = set('了之的时节天气一声')


def is_objective_query(query):
    """查询去掉所有客观词后无残留（仅剩助词）→ 判为纯名词/时令查询。"""
    q = (query or '').strip()
    if not q:
        return False
    residue = q
    for term in sorted(OBJECTIVE_TERMS, key=len, reverse=True):
        residue = residue.replace(term, '|')   # 占位防回配
    residue = ''.join(ch for ch in residue if ch not in STOP_CHARS and ch not in '|，。！？；、')
    return residue == ''


def title_match_ids(db_path, query, min_len=2):
    """标题词面命中：查询词（≥2 字）原样出现在诗题中是最强意图信号
    （如「今日立冬」→《立冬夜舟中作》）。FTS 引句通道 min_len=4 会漏掉短词，
    且 LIKE 标题扫全表仅毫秒级。"""
    q = (query or '').strip()
    if len(q) < min_len:
        return set()
    # 滑动二字窗口：查询含「立冬」即命中《立冬夜舟中作》，无需整串出现
    grams = sorted({q[i:i + 2] for i in range(len(q) - 1)})
    try:
        con = sqlite3.connect(db_path)
        ids = set()
        for g2 in grams:
            safe = g2.replace('\\', '\\\\').replace('%', r'\%').replace('_', r'\_')
            rows = con.execute(
                "SELECT id FROM poems_zh_hans WHERE title LIKE ? ESCAPE '\\' LIMIT 20",
                (f'%{safe}%',)).fetchall()
            ids.update(r[0] for r in rows)
        con.close()
        return ids
    except sqlite3.Error:
        return set()


def quote_boost_for(metas, fts_ids, boost=0.30):
    """把引句命中的 poem_id 转成 chunk 级加分阵（None 表示无命中）。
    +0.30：引用原句是极强的意图信号，需盖过题材相近诗的语义分差
    （无名诗稠密分可低至 0.45，+0.15 会被 0.68 的主题诗压住）"""
    if not fts_ids:
        return None
    return np.array([boost if m["poem_id"] in fts_ids else 0.0
                     for m in metas], dtype=np.float32)


# 剧曲残段（西厢记/窦娥冤等剧本摘出的单曲：题含“第X本/折”或“宫调/曲牌”斜杠）：
# 语料完整保留，但检索不呈现——以“诗”的形态残缺且题不可读，会污染正常查询结果
PLAY_TITLE_RE = re.compile(r'第[一二三四五六七八九十百零0-9]+[本折]|(正宫|仙吕|中吕|南吕|越调|双调|黄钟|大石|般涉)/')


def semantic_top(vectors, metas, qvec, top, chunk_tiers=None, tier_weight=0.0,
                 quote_boost=None):
    """向量召回 + tier 加权 + 引句精确匹配加权 + 按诗去重，返回 [(meta, score), ...]"""
    scores = vectors.astype(np.float32) @ qvec
    if chunk_tiers is not None and tier_weight:
        scores = scores + tier_weight * chunk_tiers
    if quote_boost is not None:
        scores = scores + quote_boost
    order = np.argsort(-scores)[: top * 40]
    best, meta_by_poem = {}, {}
    for i in order:
        if PLAY_TITLE_RE.search(metas[i]["title"]):
            continue
        pid = metas[i]["poem_id"]
        if pid not in best or scores[i] > best[pid]:
            best[pid] = float(scores[i])
            meta_by_poem[pid] = metas[i]
        if len(best) >= top * 4:
            break
    ranked = sorted(best.items(), key=lambda kv: -kv[1])[:top]
    return [(meta_by_poem[pid], score) for pid, score in ranked]


def main():
    ap = argparse.ArgumentParser(description="意境搜诗")
    ap.add_argument("query", help="你的现代白话描述，如：最近有点迷茫，看不清前路")
    ap.add_argument("--db", default="poetry.db")
    ap.add_argument("--index", default="index")
    ap.add_argument("--model", default=None, help="覆盖索引里记录的嵌入模型")
    ap.add_argument("--top", type=int, default=5, help="返回前 N 首")
    ap.add_argument("--llm", action="store_true", help="先用大模型改写查询（在线 API 或本机 Ollama）")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-api-base", default=None,
                    help="OpenAI 兼容 API 地址，如 https://open.bigmodel.cn/api/paas/v4")
    ap.add_argument("--llm-api-key", default=None)
    ap.add_argument("--rerank", action="store_true", help="用 bge-reranker-v2-m3 精排")
    ap.add_argument("--tier-weight", type=float, default=0.03,
                    help="名气档位加权系数（0 关闭）")
    args = ap.parse_args()

    vectors, metas, info = load_index(args.index)
    ctiers = chunk_tiers_for(metas, load_tiers(args.db))
    model_name = args.model or info["model"]

    query_text = args.query
    if args.llm:
        llm = {
            "api_base": args.llm_api_base or os.getenv("LLM_API_BASE"),
            "api_key": args.llm_api_key or os.getenv("LLM_API_KEY"),
            "model": args.llm_model or os.getenv("LLM_MODEL"),
        }
        query_text = rewrite_query(args.query, llm) or args.query

    q = encode_query(model_name, query_text)
    qboost = quote_boost_for(metas, fts_quote_ids(args.db, args.query))

    # 向量已归一化，点积即余弦相似度。几十万 x 一千维以内，直接矩阵乘即可。
    candidates = semantic_top(vectors, metas, q, args.top, ctiers, args.tier_weight, qboost)
    poems = fetch_poems(args.db, [m["poem_id"] for m, _ in candidates])

    if args.rerank:
        from sentence_transformers import CrossEncoder
        print("\n[bge-reranker-v2-m3 精排中...]")
        cross = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)
        pairs = [(args.query, poems[m["poem_id"]][1][:600]) for m, _ in candidates]
        rr = cross.predict(pairs)
        candidates = [(m, float(s)) for (m, _), s in sorted(
            zip(candidates, rr), key=lambda t: -t[1])]

    print(f"\n查询：{args.query}\n最贴近意境的 {len(candidates)} 首：")
    for meta, score in candidates:
        _, content = poems[meta["poem_id"]]
        display(meta, content, score)


if __name__ == "__main__":
    main()
