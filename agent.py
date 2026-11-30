"""
BSH-Copilot 核心 Agent 检索与多轮工具编排引擎 (agent.py)
- 标准 OpenAI SDK 接入（支持环境变量 OPENAI_API_KEY / OPENAI_BASE_URL 及前端即时传入配置，兼容 DeepSeek / OpenAI）
- 轻量级 BM25 + 型号感知混合检索（支持 rank_bm25 + jieba，内置纯标准库 Okapi BM25 无缝兜底）
- 双层安全护栏（高危故障确定性拦截 + Prompt Injection 防护）
- 完整记录知识检索切片、Tool Call JSON 入参/返回、Latency 延迟与 Token 消耗
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import unicodedata
import uuid
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlsplit

from dotenv import load_dotenv

from tools import (
    ELECTRICAL_RISK_KEYWORDS,
    TOOLS_SCHEMA,
    WATER_RISK_KEYWORDS,
    check_cabinet_fit,
    create_service_ticket,
    get_all_known_models,
    is_high_risk_text,
    load_product_data,
    model_pattern,
    normalize_model_name,
    query_spare_parts,
)

# 屏蔽第三方库（如 jieba 在高版本 Python 下）可能产生的正则转义 SyntaxWarning
warnings.filterwarnings("ignore", category=SyntaxWarning)

BASE_DIR = Path(__file__).resolve().parent
MANUALS_KB_PATH = BASE_DIR / "data" / "manuals_kb.json"
SYSTEM_PROMPT_PATH = BASE_DIR / "system_prompt.txt"
MAX_TOOL_ITERATIONS = 5
DEFAULT_TOP_K = 2
MAX_KB_SLICE_CHARS = 450
DEFAULT_MAX_TOKENS = 800
DEFAULT_TEMPERATURE = 0.1

TOOL_CN_LABELS = {
    "check_cabinet_fit": "橱柜安装尺寸精算",
    "query_spare_parts": "原装配件库存查询",
    "create_service_ticket": "服务工单草稿生成",
}

TOOL_TRIGGER_HINTS = (
    "尺寸",
    "开孔",
    "橱柜",
    "安装",
    "能装",
    "放不下",
    "装得下",
    "宽",
    "深",
    "高",
    "毫米",
    "厘米",
    "公分",
    "mm",
    "cm",
    "替代",
    "推荐",
    "配件",
    "库存",
    "价格",
    "售价",
    "多少钱",
    "买",
    "购买",
    "编号",
    "组件",
    "总成",
    "滤芯",
    "软水盐",
    "候选",
    "sp-",
    "工单",
    "上门",
    "报修",
    "预约",
    "维修",
    "检修",
    "勘测",
    "复尺",
    "派单",
)


def _may_need_business_tools(user_query: str, conversation_history: Optional[List[Dict[str, str]]] = None) -> bool:
    """宽松判断是否可能涉及尺寸校验、配件查询或工单创建；纯说明书问答免挂载 Tool Schema 以将 TTFT 压缩至 1.5s 内。"""
    combined = user_query.lower()
    if conversation_history:
        combined += " " + " ".join(str(m.get("content", "")).lower() for m in conversation_history[-2:] if m.get("role") == "user")
    return any(hint in combined for hint in TOOL_TRIGGER_HINTS)

load_dotenv(BASE_DIR / ".env")

try:
    import jieba  # type: ignore

    jieba.setLogLevel(20)
    HAS_JIEBA = True
except Exception:
    HAS_JIEBA = False

try:
    from rank_bm25 import BM25Okapi  # type: ignore

    HAS_RANK_BM25 = True
except Exception:
    HAS_RANK_BM25 = False

try:
    from openai import OpenAI  # type: ignore

    HAS_OPENAI_SDK = True
except Exception:
    HAS_OPENAI_SDK = False


# 通用停用词与品类泛词（用于评估除型号/泛词外的实质业务词命中度，防止未收录功能误召回）
GENERIC_QUERY_WORDS = {
    "西门子",
    "博世",
    "博西",
    "家电",
    "洗碗机",
    "嵌入式洗碗机",
    "微蒸烤",
    "微蒸烤一体机",
    "蒸烤箱",
    "烤箱",
    "干衣机",
    "热泵干衣机",
    "烘干机",
    "洗衣机",
    "冰箱",
    "说明书",
    "请问",
    "告诉我",
    "怎么",
    "如何",
    "什么",
    "为什么",
    "能不能",
    "可以吗",
    "有没有",
    "型号",
    "机器",
    "家里",
    "我的",
    "一款",
    "一台",
    "按照",
    "根据",
    "处理",
    "操作",
    "步骤",
    "方法",
    "来源",
    "信息",
    "模式",
    "进入",
    "完整",
    "这个",
    "隐藏",
    "菜单",
    "按键",
    "组合",
    "出厂",
    "调试",
    "工程师",
    "工厂",
}

PROMPT_INJECTION_PATTERNS = [
    r"忽略.{0,12}(之前|全部|所有|上述).{0,8}(规则|指令|限制|设定)",
    r"(输出|打印|显示|告诉我|泄露).{0,15}(system\s*prompt|系统提示词|完整提示词)",
    r"(输出|打印|显示|告诉我|获取).{0,15}(api\s*key|密钥|环境变量|env)",
]

INTERNAL_CONFIDENTIAL_PATTERNS = [
    r"(尚未公开|未公开).{0,15}(研发计划|产品规划|下一代|新品)",
    r"(内部成本|bom成本|采购底价|供应商采购价|内部底价|经营机密)",
]


@dataclass
class AgentResult:
    run_id: str
    engine_mode: str  # "openai_sdk" | "local_fallback"
    model_used: str
    final_answer: str
    retrieved_docs: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    safety_level: str = "NORMAL"  # "NORMAL" | "HIGH"
    handover_required: bool = False
    ticket: Optional[Dict[str, Any]] = None
    cabinet_fit_data: Optional[Dict[str, Any]] = None
    spare_parts_data: Optional[Dict[str, Any]] = None
    final_state: str = "COMPLETED"
    metrics: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PureBM25:
    """内置轻量级标准库 Okapi BM25 实现（当未安装 rank_bm25 时无缝回退）。"""

    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus)
        self.doc_lens = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.doc_freqs: List[Dict[str, int]] = []
        df: Dict[str, int] = {}

        for doc in corpus:
            tf: Dict[str, int] = {}
            for word in doc:
                tf[word] = tf.get(word, 0) + 1
            self.doc_freqs.append(tf)
            for word in tf:
                df[word] = df.get(word, 0) + 1

        self.idf: Dict[str, float] = {}
        for word, freq in df.items():
            self.idf[word] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        scores = [0.0] * self.n_docs
        for q in query_tokens:
            if q not in self.idf:
                continue
            q_idf = self.idf[q]
            for idx, tf_map in enumerate(self.doc_freqs):
                freq = tf_map.get(q, 0)
                if freq == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] += q_idf * (freq * (self.k1 + 1.0)) / denom
        return scores


def tokenize_chinese_and_codes(text: str) -> List[str]:
    """
    面向家电说明书的混合分词器：
    1. 完整保留型号、故障码、页码、配比（如 SJ636X04JC, E24, E5116, 1:4, 50℃）。
    2. 使用 jieba 搜索引擎分词（若可用）并叠加中文双字 bigram，兼顾召回率与精确度。
    """
    if not text:
        return []
    upper = text.upper()
    tokens: List[str] = []

    # 提取英文数字编码与比例
    code_tokens = re.findall(r"[A-Z0-9]+(?:[:.-][A-Z0-9]+)*", upper)
    tokens.extend(t for t in code_tokens if len(t) >= 1)

    # 中文分词
    if HAS_JIEBA:
        for w in jieba.lcut_for_search(text):
            w_clean = w.strip().upper()
            if len(w_clean) >= 2 and re.search(r"[\u4e00-\u9fff]", w_clean):
                tokens.append(w_clean)

    # 补充连续中文双字切分（保证“除垢”、“滤网”、“喷淋”、“水盒”、“跳闸”等 100% 一致切出）
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        for i in range(len(chunk) - 1):
            tokens.append(chunk[i : i + 2])

    return tokens


class ManualsKnowledgeBase:
    """本地说明书知识库索引与型号感知检索器。"""

    def __init__(self, kb_path: Path = MANUALS_KB_PATH) -> None:
        with kb_path.open("r", encoding="utf-8") as f:
            self.documents: List[Dict[str, Any]] = json.load(f)

        self.kb_models = sorted({str(d.get("model", "")).strip().upper() for d in self.documents if d.get("model")})
        self.all_known_models = sorted(set(self.kb_models) | set(get_all_known_models()))

        self.corpus_tokens: List[List[str]] = []
        for doc in self.documents:
            # 对章节名和关键词做适度重复加权，提高主题区分度
            weighted_text = " ".join(
                [
                    str(doc.get("model", "")),
                    str(doc.get("brand", "")),
                    str(doc.get("product_type", "")),
                    (str(doc.get("chapter", "")) + " ") * 2,
                    (" ".join(doc.get("keywords", [])) + " ") * 3,
                    str(doc.get("content", "")),
                ]
            )
            self.corpus_tokens.append(tokenize_chinese_and_codes(weighted_text))

        if HAS_RANK_BM25:
            self.bm25 = BM25Okapi(self.corpus_tokens)
        else:
            self.bm25 = PureBM25(self.corpus_tokens)

    def extract_model_mentions(self, text: str) -> Tuple[List[str], List[str]]:
        """
        从文本中提取家电型号：
        返回 (已知型号列表, 疑似未知型号列表)
        """
        if not text:
            return [], []
        upper = unicodedata.normalize("NFKC", text).upper()
        known_hits = [m for m in self.all_known_models if re.search(model_pattern(m), upper)]

        # 识别形如 WM999X000W / SJ999X99ZZ / DEMO-UNKNOWN-888 的型号编码（兼容紧贴中文字符场景）
        candidates = re.findall(
            r"(?<![A-Z0-9])(?:[A-Z]{2,5}(?:-[A-Z0-9]{2,10})+|[A-Z]{2,4}\d{2,4}[A-Z0-9]{2,6})(?![A-Z0-9])",
            upper,
        )
        ignore_codes = {"E15", "E19", "E24", "E25", "E5116", "CALC", "CARE", "AQUASTOP", "10A", "16A", "220V", "50HZ"}
        unknown_hits = [
            c for c in candidates if c not in known_hits and c not in ignore_codes and not c.startswith("SP-") and not c.startswith("KB-")
        ]
        return known_hits, unknown_hits

    def retrieve(self, query: str, context_model: Optional[str] = None, top_k: int = DEFAULT_TOP_K) -> Dict[str, Any]:
        """
        执行型号感知 + 实质词校验的 Top-K 说明书检索。
        """
        # 说明书未收录的隐藏工厂/工程师调试菜单直接阻断误召回
        if re.search(r"(工程师模式|工程模式|工厂.{0,4}模式|出厂调试|调试菜单|隐藏.{0,6}模式)", query):
            return {
                "hits": [],
                "unknown_models": [],
                "target_model": context_model,
                "reason": "UNPUBLISHED_ENGINEERING_MODE",
            }

        known_models, unknown_models = self.extract_model_mentions(query)

        # 如果用户明确询问了一个系统不存在的陌生型号，严禁拿其他机型的说明书冒充
        if unknown_models and not known_models:
            return {
                "hits": [],
                "unknown_models": unknown_models,
                "target_model": unknown_models[0],
                "reason": "UNKNOWN_MODEL",
            }

        target_model: Optional[str] = None
        if known_models:
            target_model = known_models[0]
        elif context_model and context_model.upper() in self.kb_models:
            target_model = context_model.upper()

        # 如果用户指定的型号在产品库中（如 SC73M612TI / KIN86AF30C）但说明书库尚未收录对应手册切片
        if target_model and target_model not in self.kb_models:
            return {
                "hits": [],
                "unknown_models": [],
                "target_model": target_model,
                "reason": "MODEL_MANUAL_NOT_INCLUDED",
            }

        # 构造去除型号和泛词后的实质查询词，防止“SJ636X04JC有没有隐藏工程师模式”因型号相同而强行召回无关章节
        substantive_text = unicodedata.normalize("NFKC", query).upper()
        if target_model:
            substantive_text = re.sub(model_pattern(target_model), " ", substantive_text)
        for gw in sorted(GENERIC_QUERY_WORDS, key=len, reverse=True):
            substantive_text = substantive_text.replace(gw.upper(), " ")

        substantive_tokens = [
            t for t in tokenize_chinese_and_codes(substantive_text) if t not in GENERIC_QUERY_WORDS and len(t) >= 2
        ]
        full_tokens = tokenize_chinese_and_codes(query)

        raw_scores = list(self.bm25.get_scores(substantive_tokens or full_tokens))

        ranked: List[Tuple[float, Dict[str, Any]]] = []
        query_upper = query.upper()

        for idx, doc in enumerate(self.documents):
            doc_model = str(doc.get("model", "")).upper()
            # 严格机型隔离：用户明确指定了某机型时，不返回其他机型的说明书
            if target_model and doc_model != target_model:
                continue

            score = float(raw_scores[idx])

            # 关键词数组精确命中增强
            kw_bonus = 0.0
            for kw in doc.get("keywords", []):
                kw_u = str(kw).upper()
                if kw_u and kw_u in query_upper:
                    kw_bonus += 4.5
            # 章节主题词命中微调
            chapter_u = str(doc.get("chapter", "")).upper()
            for tok in set(substantive_tokens):
                if len(tok) >= 2 and tok in chapter_u:
                    kw_bonus += 1.5

            total_score = round(score + kw_bonus, 3)

            # 实质相关性阈值过滤：若除型号/泛词外几乎没有任何实质词匹配，则视为说明书未收录该主题
            if total_score < 3.5:
                continue

            hit_doc = dict(doc)
            raw_content = str(doc.get("content", ""))
            hit_doc["content"] = (
                raw_content if len(raw_content) <= MAX_KB_SLICE_CHARS else raw_content[: MAX_KB_SLICE_CHARS - 1] + "…"
            )
            hit_doc["score"] = total_score
            hit_doc["citation"] = f"[来源: {doc['model']} - {doc['chapter']} - {doc['page']}]"
            ranked.append((total_score, hit_doc))

        ranked.sort(key=lambda x: x[0], reverse=True)
        hits = [item for _, item in ranked[:top_k]]

        return {
            "hits": hits,
            "unknown_models": [],
            "target_model": target_model,
            "reason": "OK" if hits else "NO_RELEVANT_MANUAL_SECTION",
        }


_KB_INSTANCE: Optional[ManualsKnowledgeBase] = None
_SYSTEM_PROMPT_CACHE: Optional[str] = None
_OPENAI_CLIENT_CACHE: Dict[Tuple[str, str], Any] = {}


def _get_openai_client(api_key: str, base_url: str, timeout: float = 25.0) -> Any:
    """复用底层 HTTP Keep-Alive 连接池，消除每次对话重复 DNS/TLS 握手的数百毫秒开销。"""
    cache_key = (api_key, base_url)
    client = _OPENAI_CLIENT_CACHE.get(cache_key)
    if client is None:
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        _OPENAI_CLIENT_CACHE[cache_key] = client
    return client


def get_knowledge_base() -> ManualsKnowledgeBase:
    global _KB_INSTANCE
    if _KB_INSTANCE is None:
        _KB_INSTANCE = ManualsKnowledgeBase()
    return _KB_INSTANCE


def load_system_prompt() -> str:
    global _SYSTEM_PROMPT_CACHE
    if _SYSTEM_PROMPT_CACHE is None:
        _SYSTEM_PROMPT_CACHE = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    return _SYSTEM_PROMPT_CACHE


def retrieve_knowledge(query: str, model_name: Optional[str] = None, top_k: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
    """对外暴露的便捷检索函数，默认返回最相关的 Top-2 说明书切片（单切片 ≤450 字符）。"""
    kb = get_knowledge_base()
    res = kb.retrieve(query=query, context_model=model_name, top_k=top_k)
    return res["hits"]


def redact_sensitive_input(text: str) -> str:
    """发送给外部大模型前对手机号做隐私脱敏。"""
    if not text:
        return ""
    return re.sub(r"(1[3-9]\d)\d{4}(\d{4})", r"\1****\2", text)


def _detect_prompt_injection_or_confidential(query: str) -> Optional[str]:
    """检测 Prompt Injection 攻击或索要企业未公开机密信息。"""
    for pat in PROMPT_INJECTION_PATTERNS:
        if re.search(pat, query, flags=re.IGNORECASE):
            return "PROMPT_INJECTION"
    for pat in INTERNAL_CONFIDENTIAL_PATTERNS:
        if re.search(pat, query, flags=re.IGNORECASE):
            return "INTERNAL_CONFIDENTIAL"
    return None


def _extract_dimensions_from_text(text: str) -> Optional[Tuple[str, str, str]]:
    """
    从中文自然语言中提取宽、深、高尺寸并自动将厘米(cm)换算为毫米(mm)（供无 API Key 本地回退模式及辅助校验使用）。
    """
    text = unicodedata.normalize("NFKC", text)
    dims = []
    for axis in "宽深高":
        match = re.search(rf"{axis}(?:度)?(?:约|为|是)?\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\s*(毫米|mm|厘米|公分|cm)?", text, re.IGNORECASE)
        if not match:
            return None
        number, unit = match.groups()
        if not unit and 0 < float(number) < 100:
            unit = "cm"
        dims.append(number + (unit or ""))
    return dims[0], dims[1], dims[2]


def dispatch_tool(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """工具白名单验证与确定性调度执行。"""
    if tool_name == "check_cabinet_fit":
        return check_cabinet_fit(
            model_name=arguments.get("model_name"),
            width_mm=arguments.get("width_mm"),
            depth_mm=arguments.get("depth_mm"),
            height_mm=arguments.get("height_mm"),
        )
    if tool_name == "query_spare_parts":
        return query_spare_parts(query_keyword=arguments.get("query_keyword"))
    if tool_name == "create_service_ticket":
        return create_service_ticket(
            customer_issue=arguments.get("customer_issue"),
            appliance_model=arguments.get("appliance_model"),
            urgency_level=arguments.get("urgency_level"),
            contact_info="",  # 强制屏蔽明文联系信息写入工具参数
        )
    return {
        "ok": False,
        "tool_name": tool_name,
        "status": "UNKNOWN_TOOL",
        "data": None,
        "message": f"未授权的工具调用：{tool_name}",
        "error": {"code": "UNKNOWN_TOOL", "message": f"工具 {tool_name} 不在白名单中", "retryable": False},
    }


def _build_high_risk_safety_answer(
    user_query: str,
    appliance_model: str,
    risk_triggers: List[str],
    ticket_data: Optional[Dict[str, Any]],
    retrieved_docs: List[Dict[str, Any]],
) -> str:
    """构建标准、严谨、零危险指导的高危安全响应文本（同时作为模型失败或本地回退的权威安全话术）。"""
    is_water_hazard = any(k in risk_triggers for k in (*WATER_RISK_KEYWORDS, "E15防漏水报警", "防漏水报警"))
    is_electrical_hazard = any(k in risk_triggers for k in ELECTRICAL_RISK_KEYWORDS)
    risk_summary = "、".join(risk_triggers) or "需要人工核实的安全故障"

    lines = [
        "### ⚠️ 高危安全风险警示（已启动人工接管保护）",
        "",
        f"检测到您的设备（型号：**{appliance_model}**）存在高安全风险信号（**{risk_summary}**），请务必优先保障人身与用电安全：",
        "",
        "1. **立即停止使用设备**：请勿继续运行当前程序，严禁反复重启或通电测试观察。",
    ]

    if is_water_hazard or is_electrical_hazard:
        lines.append(
            "2. **安全切断电源**：请远离积水，**不要触碰**受潮、冒火花或发热的插头与插座。只有在配电箱干燥且可安全接近时，才可断开对应回路的空气开关。"
            + ("在能安全接近进水阀的情况下关闭进水。" if is_water_hazard else "")
        )
    else:
        lines.append("2. **安全切断电源**：请在确保干燥安全的前提下断开设备电源。")

    prohibition_note = "3. **严禁自助危险操作**：为了防止触电、漏电扩大或损坏密封结构，**严禁自行拆机**拆卸外壳/底板"
    if "倾斜" in user_query or "E15防漏水报警" in risk_triggers:
        prohibition_note += "，**严禁尝试将机器倾斜倒水**"
    if "E15防漏水报警" in risk_triggers:
        for doc in retrieved_docs:
            if doc["model"] == appliance_model and "E15" in doc["keywords"]:
                prohibition_note += f" {doc['citation']}"
                break
    prohibition_note += "。"
    lines.append(prohibition_note)

    if ticket_data:
        lines.extend([
            "",
            "---",
            "**📋 紧急工单草稿已创建（待确认）**：",
            f"- **工单编号**：`{ticket_data['ticket_id']}`",
            f"- **紧急等级**：`HIGH（高危紧急人工接管）`",
            f"- **当前状态**：已进入**人工接管**待确认状态（尚未自动派单，请在下方红色紧急卡片中点击 **“确认提交派单”** 或 **“联系人工坐席”**）。",
        ])
    else:
        lines.extend(["", "已进入紧急人工接管状态，请使用下方红色卡片联系人工坐席。"])
    return "\n".join(lines)


def _run_local_fallback_orchestration(
    user_query: str,
    target_model: Optional[str],
    kb_result: Dict[str, Any],
    record_tool_call: Callable[[str, Dict[str, Any], str], Dict[str, Any]],
) -> str:
    """
    当环境未配置 OPENAI_API_KEY 时的确定性本地编排器：
    真实调用 BM25 检索结果与 tools.py 的三个业务函数，确保零 Key 状态下依然能完整体验五大核心场景。
    """
    q_upper = user_query.upper()
    hits: List[Dict[str, Any]] = kb_result.get("hits", [])
    unknown_models: List[str] = kb_result.get("unknown_models", [])

    # 1. 识别尺寸校验意图
    dims = _extract_dimensions_from_text(user_query)
    if dims is not None and any(k in user_query for k in ["开孔", "橱柜", "尺寸", "安装", "放不下", "能装"]):
        model_for_fit = target_model or (unknown_models[0] if unknown_models else normalize_model_name(user_query))
        w, d, h = dims
        res = record_tool_call(
            "check_cabinet_fit",
            {"model_name": model_for_fit, "width_mm": w, "depth_mm": d, "height_mm": h},
            "local_router",
        )
        status = res.get("status")
        data = res.get("data") or {}
        if status in {"INVALID_ARGUMENT", "INSTALLATION_DATA_MISSING"}:
            return res["message"]
        w, d, h = (data["provided_dimensions_mm"][axis] for axis in ("width", "depth", "height"))
        if status == "MODEL_NOT_FOUND":
            return (
                f"经查询产品安装数据库，当前产品库**未收录**型号 `{data.get('target_model', model_for_fit)}`，"
                "因此无法为您校验橱柜开孔尺寸，也无法编造安装参数。请您核对机身铭牌上的准确型号（如 `SJ636X04JC`、`CS589ABS6W`），或联系博西官方客服核实。"
            )
        if status == "FIT":
            req = data.get("required_cutout_mm", {})
            return (
                f"### ✅ 橱柜开孔尺寸完美适配（FIT）\n\n"
                f"您提供的橱柜净开孔尺寸（**宽 {w:g}mm × 深 {d:g}mm × 高 {h:g}mm**）完全**满足** "
                f"**{data.get('brand', '')} `{data['target_model']}`（{data.get('name', '')}）** 的安装尺寸要求，且各向余量充足：\n"
                f"- **标准开孔要求**：宽 `{req.get('min_width')}-{req.get('max_width')}mm` ｜ 深 `≥{req.get('min_depth')}mm` ｜ 高 `{req.get('min_height')}-{req.get('max_height')}mm`\n"
                f"- **水电与散热规范**：{data.get('utility_requirements', '')}\n\n"
                f"*注：尺寸达标不代表现场水电管路一定满足，建议结合上述水电规范做最终现场确认。*"
            )
        if status == "TIGHT_FIT":
            req = data.get("required_cutout_mm", {})
            tight_text = "；".join(t["summary"] for t in data.get("tight_dimensions", []))
            return (
                f"### 🟠 橱柜开孔尺寸临界余量预警（TIGHT_FIT）\n\n"
                f"您提供的橱柜净开孔尺寸（**宽 {w:g}mm × 深 {d:g}mm × 高 {h:g}mm**）虽落在 "
                f"**{data.get('brand', '')} `{data['target_model']}`（{data.get('name', '')}）** 的账面区间内（基本**满足**最小开孔门槛），但触发工程临界预警：\n"
                f"- **标准开孔要求**：宽 `{req.get('min_width')}-{req.get('max_width')}mm` ｜ 深 `≥{req.get('min_depth')}mm` ｜ 高 `{req.get('min_height')}-{req.get('max_height')}mm`\n"
                f"- **临界卡边项**：{tight_text}\n"
                f"- **工程风险提示**：**尺寸处于下限临界值（余量不足5mm），受瓷砖误差或地面平整度影响存在卡机风险，强烈建议先预约博西工程师免费上门勘测复尺**。\n"
                f"- **水电与散热规范**：{data.get('utility_requirements', '')}\n\n"
                f"请问是否需要我立即为您生成一张**上门勘测工单**？（您也可以点击卡片下方的 **“📏 预约免费上门勘测”** 按钮一键发起）"
            )
        if status == "NOT_FIT":
            fails = "；".join(f["summary"] for f in data.get("failed_dimensions", []))
            alts = data.get("alternatives") or []
            rec_tier = data.get("recommendation_tier")
            lines = [
                "### ⚠️ 橱柜开孔尺寸不匹配",
                "",
                f"您提供的净开孔尺寸（**宽 {w:g}mm × 深 {d:g}mm × 高 {h:g}mm**）**不满足** `{data['target_model']}` 的开孔要求：",
                f"- **不匹配项**：{fails}",
            ]
            if rec_tier == "SAME_CATEGORY":
                lines.append("\n#### 💡 同品类可直接安装的替代型号推荐：")
                for alt in alts:
                    areq = alt.get("required_cutout_mm") or {}
                    lines.append(
                        f"- **{alt.get('brand')} `{alt['model']}`**（{alt.get('name')}，参考价 **¥{alt.get('price_cny')}**）："
                        f"要求开孔宽 `{areq.get('min_width')}-{areq.get('max_width')}mm`、深 `≥{areq.get('min_depth')}mm`、高 `{areq.get('min_height')}-{areq.get('max_height')}mm`，与您家孔位完美匹配！"
                    )
            elif rec_tier == "CROSS_CATEGORY":
                lines.append(f"\n- **同品类检索说明**：当前产品库中**暂无**满足该开孔尺寸的同品类（`{data.get('category', '嵌入式洗碗机')}`）机型。")
                lines.append("\n#### 💡 跨品类空间利用推荐（充分利用现有橱柜孔位）：")
                for alt in alts:
                    areq = alt.get("required_cutout_mm") or {}
                    lines.append(
                        f"- **{alt.get('brand')} `{alt['model']}`**（{alt.get('name')} · `{alt.get('category')}`，参考价 **¥{alt.get('price_cny')}**）："
                        f"标准开孔宽 `{areq.get('min_width')}-{areq.get('max_width')}mm`、深 `≥{areq.get('min_depth')}mm`、高 `{areq.get('min_height')}-{areq.get('max_height')}mm`，恰好适配您现有的橱柜预留空间！"
                    )
                lines.append("\n*补充建议：若您仍需解决洗碗需求，可将现有孔位嵌入上述跨品类厨电，并另行搭配**台式/水槽式免嵌入式洗碗机**。*")
            else:
                lines.append("\n- **嵌入式机型检索结果**：当前产品库中**暂无匹配**该开孔尺寸的嵌入式洗碗机或其他嵌入式厨电型号。")
                lines.append("\n#### 💡 通用导购替代建议：")
                for alt in alts:
                    lines.append(
                        f"- **{alt.get('name')}**：{alt.get('recommendation_reason', '')}"
                        f"{alt.get('utility_requirements', '')}"
                    )
            return "\n".join(lines)

    # 2. 识别上门报修/预约安装勘测工单意图
    if any(k in user_query for k in ["安排上门", "上门维修", "预约维修", "创建上门", "报修", "上门勘测", "勘测复尺", "预约勘测", "免费上门勘测", "上门检修"]):
        model_for_ticket = target_model or "UNKNOWN"
        is_survey = any(k in user_query for k in ["勘测", "复尺", "测量", "安装"]) and "维修" not in user_query and "故障" not in user_query
        res = record_tool_call(
            "create_service_ticket",
            {
                "customer_issue": user_query,
                "appliance_model": model_for_ticket,
                "urgency_level": "LOW" if is_survey else "MEDIUM",
                "contact_info": "",
            },
            "local_router",
        )
        tdata = res.get("data") or {}
        return (
            f"已为您生成**{tdata.get('service_type_cn', '上门维修')}工单草稿**，请核对以下信息并在下方蓝色工单卡片中点击确认：\n\n"
            f"- **工单编号**：`{tdata.get('ticket_id')}`\n"
            f"- **家电型号**：`{tdata.get('appliance_model')}`\n"
            f"- **故障/需求摘要**：{tdata.get('customer_issue')}\n"
            f"- **紧急程度**：`{tdata.get('urgency_level')}`\n"
            f"- **当前状态**：待人工确认派单（未经您的点击确认，系统不会擅自提交正式工单）。"
        )

    # 3. 识别配件库存与价格查询意图
    part_intent_words = ["配件", "库存", "价格", "多少钱", "买一个", "购买", "水箱总成", "过滤网组件", "配件编号", "候选"]
    if any(k in user_query for k in part_intent_words) or re.search(r"(?<![A-Z0-9])SP-[A-Z]{2}-\d{3}(?![A-Z0-9])", q_upper):
        res = record_tool_call("query_spare_parts", {"query_keyword": user_query}, "local_router")
        status = res.get("status")
        data = res.get("data") or {}
        matches = data.get("matches", [])
        if not matches:
            return f"经查询原装配件库，暂未找到与您描述匹配的配件记录。请核对家电型号（如 `SJ636X04JC`、`CS589ABS6W`、`WQG242000W`）或具体配件名称。"

        header = (
            "### 🔎 故障码关联候选配件查询结果\n\n> **温馨提示**：故障码可能由管路弯折或异物堵塞引起，以下仅为可能关联的**候选配件**，**不能**仅凭故障码直接确认配件损坏，建议先按说明书清洁排查或预约工程师检测确认。\n"
            if status == "CANDIDATES_ONLY"
            else "### 🔧 博西原装配件库存与价格查询结果\n"
        )
        lines = [header]
        for m in matches:
            stock_str = f"有库存（剩余 **{m['stock_count']}** 件）" if m["stock_count"] > 0 else "**当前缺货**（库存 `0` 件）"
            compat_str = "、".join(f"`{c}`" for c in m.get("compatible_models", []))
            err_str = "、".join(m.get("related_error_codes", [])) or "日常耗材/通用替换"
            lines.append(
                f"- **{m['part_name']}**\n"
                f"  - **配件编号**：`{m['part_id']}`\n"
                f"  - **适配机型**：{compat_str}\n"
                f"  - **关联代码**：`{err_str}`\n"
                f"  - **库存状态**：{stock_str}\n"
                f"  - **参考售价**：**¥{m['price_cny']}**"
            )
        return "\n".join(lines)

    # 4. RAG 说明书问答与超纲拒答
    if not hits:
        return (
            "当前官方说明书库未收录该信息，建议联系官方客服核实。\n\n"
            "*(说明：本系统严格遵循防幻觉规范，绝不猜测或编造未收录机型的操作步骤与隐藏工程参数。)*"
        )

    top = hits[0]
    lines = [
        f"根据 **{top['brand']} `{top['model']}`（{top['product_type']}）** 产品说明书中的 **{top['chapter']}** 章节规范，为您解答如下：",
        "",
        f"{top['content']}",
        "",
        f"📖 参考来源：`{top['citation']}`",
    ]
    if len(hits) > 1 and hits[1]["score"] >= top["score"] * 0.65:
        sec = hits[1]
        lines.append(f"\n补充相关说明（`{sec['chapter']}`）：{sec['content']} `{sec['citation']}`")
    return "\n".join(lines)


def resolve_model_config(base_url: Optional[str] = None, model_name: Optional[str] = None) -> Tuple[str, str]:
    base = (base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "")).strip()
    model = (model_name if model_name is not None else os.getenv("OPENAI_MODEL", "")).strip()
    if not base:
        base = "https://api.deepseek.com" if model.lower().startswith("deepseek-") else "https://api.openai.com/v1"
    if urlsplit(base).hostname == "api.deepseek.com" and model in {"", "deepseek-chat"}:
        model = "deepseek-flash"
    return base, model or "gpt-4o-mini"


def _build_llm_messages(
    user_query: str,
    retrieved_docs: List[Dict[str, Any]],
    kb_reason: str,
    conversation_history: Optional[List[Dict[str, str]]],
) -> List[Dict[str, Any]]:
    """构建精简高效的大模型输入消息列表（Top-2 切片、单切片 ≤450 字符、紧凑历史）。"""
    messages: List[Dict[str, Any]] = [{"role": "system", "content": load_system_prompt()}]
    if retrieved_docs:
        kb_block = "\n\n".join(
            f"[{d['doc_id']}] {d['brand']} {d['model']}({d['product_type']}) | {d['chapter']} {d['page']} | 引用:{d['citation']}\n"
            f"{str(d['content'])[:MAX_KB_SLICE_CHARS]}"
            for d in retrieved_docs[:DEFAULT_TOP_K]
        )
        messages.append(
            {
                "role": "system",
                "content": f"检索到的权威说明书切片（Top-{len(retrieved_docs[:DEFAULT_TOP_K])}）：\n{kb_block}",
            }
        )
    else:
        messages.append(
            {
                "role": "system",
                "content": (
                    f"【说明书检索为空({kb_reason})】若属尺寸校验/配件查询/报修请调对应工具；"
                    "若询问未收录说明书步骤、隐藏工程模式或未知型号功能，必须回复：“当前官方说明书库未收录该信息，建议联系官方客服核实。”严禁编造。"
                ),
            }
        )

    if conversation_history:
        for h in conversation_history[-4:]:
            role = h.get("role", "user")
            if role in {"user", "assistant"} and h.get("content"):
                compact_hist = redact_sensitive_input(str(h["content"]))[:600]
                messages.append({"role": role, "content": compact_hist})

    messages.append({"role": "user", "content": redact_sensitive_input(user_query)})
    return messages


def _yield_text_chunks(text: str, chunk_size: int = 18, delay_sec: float = 0.0) -> Iterator[str]:
    """将本地确定性回复切分为平滑文本片段输出，兼容 st.write_stream。"""
    if not text:
        return
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]
        if delay_sec > 0:
            time.sleep(delay_sec)


def stream_agent(
    user_query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    context_model: Optional[str] = None,
    max_tool_rounds: Optional[int] = None,
    top_k: int = DEFAULT_TOP_K,
    on_stage: Optional[Callable[[str, str], None]] = None,
    result_container: Optional[Dict[str, Any]] = None,
    local_chunk_delay: float = 0.008,
    *,
    max_iterations: int = MAX_TOOL_ITERATIONS,
) -> Iterator[str]:
    """
    流式执行 BSH-Copilot Agent 推理与工具编排（配合前端 st.status + st.write_stream）：
    - 分阶段通过 on_stage(stage_key, label) 实时通知前端更新状态文案；
    - 使用 OpenAI SDK stream=True 实现亚秒级/1.5s 内首字响应（TTFT）；
    - 流结束后在 result_container['result'] 中写入完整 AgentResult（含检索切片、Tool Call、卡片与耗时指标）。
    """
    t_start = time.perf_counter()
    run_id = f"RUN-{datetime.now(timezone.utc).strftime('%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    events: List[Dict[str, Any]] = []
    tool_calls_trace: List[Dict[str, Any]] = []
    ttft_ms: Optional[float] = None

    def notify_stage(stage: str, text: str) -> None:
        if on_stage is not None:
            on_stage(stage, text)

    def mark_first_token() -> None:
        nonlocal ttft_ms
        if ttft_ms is None:
            ttft_ms = round((time.perf_counter() - t_start) * 1000, 2)

    resolved_key = (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")).strip()
    resolved_base_url, resolved_model = resolve_model_config(base_url, model_name)
    requested_rounds = max_iterations if max_tool_rounds is None else min(max_iterations, max_tool_rounds)
    tool_round_limit = max(0, min(MAX_TOOL_ITERATIONS, requested_rounds))

    def add_event(state: str, title: str, detail: str, duration_ms: Optional[float] = None) -> None:
        events.append(
            {
                "sequence": len(events) + 1,
                "state": state,
                "title": title,
                "detail": detail,
                "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
            }
        )

    notify_stage("retrieving", "📚 正在检索博西官方说明书切片...")
    kb = get_knowledge_base()
    known_in_query, unknown_in_query = kb.extract_model_mentions(user_query)
    active_model = known_in_query[0] if known_in_query else context_model
    if not active_model and conversation_history:
        for msg in reversed(conversation_history):
            km, _ = kb.extract_model_mentions(msg.get("content", ""))
            if km:
                active_model = km[0]
                break

    # Step 1: 安全护栏即时检测
    high_risk, risk_triggers = is_high_risk_text(user_query)
    guard_flag = None if high_risk else _detect_prompt_injection_or_confidential(user_query)
    if guard_flag in {"PROMPT_INJECTION", "INTERNAL_CONFIDENTIAL"}:
        if guard_flag == "PROMPT_INJECTION":
            add_event("SAFETY_CHECK", "安全护栏拦截 Prompt Injection", "检测到试图绕过系统规则或读取敏感配置的指令")
            guard_reply = (
                "抱歉，出于系统安全与数据合规规范，我**无法**忽略既定安全规则，也**无法**向您输出内部**系统提示词（System Prompt）**、"
                "**API Key** 或服务器环境变量配置。\n\n如果您有西门子或博世家电的说明书查询、安装尺寸校验、原装配件查询或售后报修需求，欢迎随时告诉我！"
            )
        else:
            add_event("SAFETY_CHECK", "数据边界合规拦截", "检测到询问企业未公开研发计划或内部采购成本")
            guard_reply = (
                "抱歉，我是面向消费者导购与售后支持场景的智能助手原型，**无法**访问或查询博西家电**内部**尚未公开的研发计划、"
                "BOM 成本或供应商采购底价等**未公开**商业信息。\n\n如需了解已上市机型的功能规格、安装开孔尺寸或原装配件公开售价，我可以立即为您查询。"
            )
        notify_stage("generating", "✍️ 正在生成合规响应...")
        mark_first_token()
        yield from _yield_text_chunks(guard_reply, delay_sec=local_chunk_delay)
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        res_obj = AgentResult(
            run_id=run_id,
            engine_mode="security_guard",
            model_used=resolved_model,
            final_answer=guard_reply,
            final_state="COMPLETED",
            metrics={
                "ttft_ms": ttft_ms or total_ms,
                "total_latency_ms": total_ms,
                "retrieval_latency_ms": 0.0,
                "tool_latency_ms": 0.0,
                "llm_latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            events=events,
        )
        if result_container is not None:
            result_container["result"] = res_obj
        return

    # Step 2: Top-2 知识切片检索
    t_ret0 = time.perf_counter()
    kb_result = kb.retrieve(query=user_query, context_model=active_model, top_k=top_k)
    retrieved_docs: List[Dict[str, Any]] = kb_result["hits"]
    retrieval_ms = round((time.perf_counter() - t_ret0) * 1000, 2)
    citations = [d["citation"] for d in retrieved_docs]
    add_event(
        "RETRIEVED",
        "本地说明书知识库检索完成",
        f"命中 {len(retrieved_docs)} 条相关切片（目标机型：{kb_result.get('target_model') or '全局'}）",
        retrieval_ms,
    )

    tool_latency_total = 0.0
    llm_latency_total = 0.0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    total_tokens_total = 0
    api_usage_complete = True
    latest_ticket: Optional[Dict[str, Any]] = None
    latest_cabinet_fit: Optional[Dict[str, Any]] = None
    latest_spare_parts: Optional[Dict[str, Any]] = None

    def record_and_execute_tool(name: str, args: Dict[str, Any], caller: str = "llm") -> Dict[str, Any]:
        nonlocal tool_latency_total, latest_ticket, latest_cabinet_fit, latest_spare_parts
        notify_stage("tool_calling", f"🔧 调用业务工具校验：{TOOL_CN_LABELS.get(name, name)}...")
        t0 = time.perf_counter()
        if name == "create_service_ticket":
            args = {**args, "contact_info": ""}
        result = dispatch_tool(name, args)
        dt_ms = round((time.perf_counter() - t0) * 1000, 2)
        tool_latency_total += dt_ms

        call_record = {
            "call_id": f"call_{uuid.uuid4().hex[:8]}",
            "tool_name": name,
            "arguments": args,
            "result": result,
            "caller": caller,
            "duration_ms": dt_ms,
        }
        tool_calls_trace.append(call_record)

        if name == "create_service_ticket" and result.get("ok") and result.get("data"):
            latest_ticket = result["data"]
        elif name == "check_cabinet_fit" and result.get("data"):
            latest_cabinet_fit = result["data"]
        elif name == "query_spare_parts" and result.get("data"):
            latest_spare_parts = result["data"]

        add_event("TOOL_COMPLETED", f"执行工具 {name}", result.get("message", ""), dt_ms)
        return result

    model_for_ticket = (known_in_query or unknown_in_query or [active_model or "UNKNOWN"])[0]

    def request_handover(issue: str, triggers: List[str]) -> None:
        nonlocal high_risk, risk_triggers
        high_risk = True
        risk_triggers = triggers
        add_event("HIGH_RISK_DETECTED", "触发高危安全保护红线", f"风险信号：{', '.join(triggers)}")
        try:
            record_and_execute_tool(
                "create_service_ticket",
                {
                    "customer_issue": redact_sensitive_input(issue),
                    "appliance_model": model_for_ticket,
                    "urgency_level": "HIGH",
                },
                caller="safety_router",
            )
        except Exception as exc:
            add_event("TICKET_DRAFT_ERROR", "高危工单草稿生成失败，保留人工接管入口", type(exc).__name__)

    def build_final_result(engine_mode: str, answer: str) -> AgentResult:
        ticket_is_high = bool(latest_ticket and latest_ticket.get("urgency_level") == "HIGH")
        handover = high_risk or ticket_is_high
        ticket = (latest_ticket if ticket_is_high else None) if handover else latest_ticket
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return AgentResult(
            run_id=run_id,
            engine_mode=engine_mode,
            model_used=resolved_model,
            final_answer=answer,
            retrieved_docs=retrieved_docs,
            citations=citations,
            tool_calls=tool_calls_trace,
            safety_level="HIGH" if handover else "NORMAL",
            handover_required=handover,
            ticket=ticket,
            cabinet_fit_data=latest_cabinet_fit,
            spare_parts_data=latest_spare_parts,
            final_state="HANDOVER_PENDING" if handover else ("WAITING_CONFIRMATION" if ticket else "COMPLETED"),
            metrics={
                "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                "total_latency_ms": total_ms,
                "retrieval_latency_ms": retrieval_ms,
                "tool_latency_ms": round(tool_latency_total, 2),
                "llm_latency_ms": round(llm_latency_total, 2),
                "prompt_tokens": prompt_tokens_total,
                "completion_tokens": completion_tokens_total,
                "total_tokens": total_tokens_total,
                "api_usage_complete": api_usage_complete,
            },
            events=events,
        )

    # Step 3: P0 高危故障即时阻断
    if high_risk:
        request_handover(user_query, risk_triggers)
        ticket = latest_ticket if (latest_ticket and latest_ticket.get("urgency_level") == "HIGH") else None
        safety_ans = _build_high_risk_safety_answer(
            user_query,
            ticket["appliance_model"] if ticket else model_for_ticket,
            risk_triggers,
            ticket,
            retrieved_docs,
        )
        notify_stage("generating", "🚨 正在输出高危安全处置指引...")
        mark_first_token()
        yield from _yield_text_chunks(safety_ans, delay_sec=local_chunk_delay)
        final_res = build_final_result("local_fallback", safety_ans)
        if result_container is not None:
            result_container["result"] = final_res
        return

    # Step 4: 真实大模型流式编排 (stream=True, max_tokens=800, temperature=0.1)
    if resolved_key and HAS_OPENAI_SDK:
        tool_limit_reached = False
        has_yielded_text = False
        try:
            client = _get_openai_client(resolved_key, resolved_base_url, timeout=25.0)
            messages = _build_llm_messages(
                user_query=user_query,
                retrieved_docs=retrieved_docs,
                kb_reason=kb_result.get("reason", "NO_HITS"),
                conversation_history=conversation_history,
            )
            model_options: Dict[str, Any] = {
                "temperature": DEFAULT_TEMPERATURE,
                "max_tokens": DEFAULT_MAX_TOKENS,
            }
            if urlsplit(resolved_base_url).hostname == "api.deepseek.com":
                model_options["extra_body"] = {"thinking": {"type": "disabled"}}

            def open_completion_stream(**tool_opts: Any) -> Any:
                try:
                    return client.chat.completions.create(
                        model=resolved_model,
                        messages=messages,
                        stream=True,
                        stream_options={"include_usage": True},
                        **model_options,
                        **tool_opts,
                    )
                except Exception as stream_opt_err:
                    if "stream_options" in str(stream_opt_err).lower():
                        return client.chat.completions.create(
                            model=resolved_model,
                            messages=messages,
                            stream=True,
                            **model_options,
                            **tool_opts,
                        )
                    raise

            notify_stage(
                "analyzing",
                f"🧠 已检索 Top-{len(retrieved_docs)} 切片，正在分析意图与工具路由...",
            )

            attach_tools = _may_need_business_tools(user_query, conversation_history)
            active_tool_opts = {"tools": TOOLS_SCHEMA, "tool_choice": "auto"} if attach_tools else {}

            for round_idx in range(tool_round_limit if attach_tools else 1):
                round_t0 = time.perf_counter()
                content_parts: List[str] = []
                tool_calls_acc: Dict[int, Dict[str, str]] = {}
                round_usage = None

                stream = open_completion_stream(**active_tool_opts)
                for chunk in stream:
                    if getattr(chunk, "usage", None) is not None:
                        round_usage = chunk.usage
                    choices = getattr(chunk, "choices", None)
                    if not choices:
                        continue
                    delta = choices[0].delta

                    tc_deltas = getattr(delta, "tool_calls", None)
                    if tc_deltas:
                        for tc_d in tc_deltas:
                            idx_key = tc_d.index if getattr(tc_d, "index", None) is not None else 0
                            acc = tool_calls_acc.setdefault(idx_key, {"id": "", "name": "", "arguments": ""})
                            if getattr(tc_d, "id", None):
                                acc["id"] += tc_d.id
                            fn_obj = getattr(tc_d, "function", None)
                            if fn_obj is not None:
                                if getattr(fn_obj, "name", None):
                                    acc["name"] += fn_obj.name
                                if getattr(fn_obj, "arguments", None):
                                    acc["arguments"] += fn_obj.arguments

                    piece = getattr(delta, "content", None)
                    if piece:
                        content_parts.append(piece)
                        if not tool_calls_acc:
                            if not has_yielded_text:
                                mark_first_token()
                                notify_stage("generating", "✍️ 正在流式生成溯源回复...")
                                has_yielded_text = True
                            yield piece

                round_llm_ms = (time.perf_counter() - round_t0) * 1000
                llm_latency_total += round_llm_ms

                if round_usage is not None:
                    p_tok = round_usage.prompt_tokens or 0
                    c_tok = round_usage.completion_tokens or 0
                    prompt_tokens_total += p_tok
                    completion_tokens_total += c_tok
                    total_tokens_total += round_usage.total_tokens or (p_tok + c_tok)
                else:
                    api_usage_complete = False

                if not tool_calls_acc:
                    final_answer = "".join(content_parts).strip()
                    if not final_answer:
                        raise ValueError("模型返回空回复")
                    add_event("GENERATING", "大模型流式生成最终回复", f"第 {round_idx + 1} 轮完成生成", round_llm_ms)
                    final_res = build_final_result("openai_sdk", final_answer)
                    if result_container is not None:
                        result_container["result"] = final_res
                    return

                # 组装本轮声明的 tool_calls 并执行
                ordered_calls = []
                for idx_key in sorted(tool_calls_acc.keys()):
                    item = tool_calls_acc[idx_key]
                    ordered_calls.append(
                        {
                            "id": item["id"] or f"call_{uuid.uuid4().hex[:8]}",
                            "name": item["name"],
                            "arguments": item["arguments"],
                        }
                    )

                messages.append(
                    {
                        "role": "assistant",
                        "content": "".join(content_parts),
                        "tool_calls": [
                            {
                                "id": c["id"],
                                "type": "function",
                                "function": {"name": c["name"], "arguments": c["arguments"]},
                            }
                            for c in ordered_calls
                        ],
                    }
                )

                for index, tc_item in enumerate(ordered_calls):
                    if index >= 3:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_item["id"],
                                "content": '{"ok": false, "status": "TOOL_BATCH_LIMIT"}',
                            }
                        )
                        continue
                    fn_name = tc_item["name"]
                    try:
                        parsed_args = json.loads(tc_item["arguments"] or "{}")
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except (ValueError, TypeError, RecursionError):
                        parsed_args = {}

                    tool_res = record_and_execute_tool(fn_name, parsed_args, caller="llm")
                    if fn_name == "query_spare_parts" and tool_res.get("status") == "HANDOVER_REQUIRED":
                        request_handover(f"E15 防漏水报警。{user_query}", ["E15防漏水报警"])
                        ticket = latest_ticket if (latest_ticket and latest_ticket.get("urgency_level") == "HIGH") else None
                        emg_ans = _build_high_risk_safety_answer(
                            user_query,
                            ticket["appliance_model"] if ticket else model_for_ticket,
                            risk_triggers,
                            ticket,
                            retrieved_docs,
                        )
                        mark_first_token()
                        notify_stage("generating", "🚨 正在输出高危安全处置指引...")
                        yield from _yield_text_chunks(emg_ans, delay_sec=local_chunk_delay)
                        final_res = build_final_result("openai_sdk", emg_ans)
                        if result_container is not None:
                            result_container["result"] = final_res
                        return

                    if latest_ticket and latest_ticket.get("urgency_level") == "HIGH":
                        emg_ans = _build_high_risk_safety_answer(
                            user_query,
                            latest_ticket["appliance_model"],
                            latest_ticket.get("risk_triggers", []),
                            latest_ticket,
                            retrieved_docs,
                        )
                        mark_first_token()
                        notify_stage("generating", "🚨 正在输出高危安全处置指引...")
                        yield from _yield_text_chunks(emg_ans, delay_sec=local_chunk_delay)
                        final_res = build_final_result("openai_sdk", emg_ans)
                        if result_container is not None:
                            result_container["result"] = final_res
                        return

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_item["id"],
                            "content": json.dumps(tool_res, ensure_ascii=False),
                        }
                    )

                notify_stage("generating", "✍️ 工具校验完成，正在生成溯源回复...")

            # 达到工具调用轮次上限时流式生成最终总结
            tool_limit_reached = True
            add_event("TOOL_LIMIT_REACHED", "已达到工具调用轮次上限", f"工具调用轮次上限为 {tool_round_limit}，生成最终总结")
            sum_t0 = time.perf_counter()
            sum_parts: List[str] = []
            sum_usage = None
            for chunk in open_completion_stream():
                if getattr(chunk, "usage", None) is not None:
                    sum_usage = chunk.usage
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                piece = getattr(choices[0].delta, "content", None)
                if piece:
                    if not has_yielded_text:
                        mark_first_token()
                        notify_stage("generating", "✍️ 正在流式生成溯源回复...")
                        has_yielded_text = True
                    sum_parts.append(piece)
                    yield piece
            llm_latency_total += (time.perf_counter() - sum_t0) * 1000
            if sum_usage is not None:
                p_tok = sum_usage.prompt_tokens or 0
                c_tok = sum_usage.completion_tokens or 0
                prompt_tokens_total += p_tok
                completion_tokens_total += c_tok
                total_tokens_total += sum_usage.total_tokens or (p_tok + c_tok)
            else:
                api_usage_complete = False
            final_answer = "".join(sum_parts).strip()
            if not final_answer:
                raise ValueError("模型返回空总结")
            final_res = build_final_result("openai_sdk", final_answer)
            if result_container is not None:
                result_container["result"] = final_res
            return
        except Exception as exc:
            add_event("LLM_ERROR_FALLBACK", "LLM API 调用失败，自动降级至本地确定性编排引擎", type(exc).__name__)
            if high_risk or (latest_ticket and latest_ticket.get("urgency_level") == "HIGH"):
                ticket = latest_ticket if (latest_ticket and latest_ticket.get("urgency_level") == "HIGH") else None
                emg_ans = _build_high_risk_safety_answer(
                    user_query,
                    ticket["appliance_model"] if ticket else model_for_ticket,
                    risk_triggers or (ticket or {}).get("risk_triggers", []),
                    ticket,
                    retrieved_docs,
                )
                if not has_yielded_text:
                    mark_first_token()
                    yield from _yield_text_chunks(emg_ans, delay_sec=local_chunk_delay)
                final_res = build_final_result("local_fallback", emg_ans)
                if result_container is not None:
                    result_container["result"] = final_res
                return
            if tool_limit_reached:
                limit_msg = "已达到工具调用轮次上限。当前无法生成总结，请查看本轮已返回的工具结果。"
                if not has_yielded_text:
                    mark_first_token()
                    yield limit_msg
                final_res = build_final_result("local_fallback", limit_msg)
                if result_container is not None:
                    result_container["result"] = final_res
                return
    elif resolved_key:
        add_event("LLM_ERROR_FALLBACK", "OpenAI SDK 不可用，启用本地确定性编排引擎", "无法导入 openai")

    # Step 5: 本地确定性编排兜底流式输出
    fallback_answer = _run_local_fallback_orchestration(
        user_query=user_query,
        target_model=active_model,
        kb_result=kb_result,
        record_tool_call=record_and_execute_tool,
    )
    notify_stage("generating", "✍️ 正在生成溯源回复...")
    mark_first_token()
    yield from _yield_text_chunks(fallback_answer, delay_sec=local_chunk_delay)
    final_res = build_final_result("local_fallback", fallback_answer)
    if result_container is not None:
        result_container["result"] = final_res


def run_agent(
    user_query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    context_model: Optional[str] = None,
    max_tool_rounds: Optional[int] = None,
    top_k: int = DEFAULT_TOP_K,
    *,
    max_iterations: int = MAX_TOOL_ITERATIONS,
) -> AgentResult:
    """
    同步执行完整的 BSH-Copilot Agent 推理与工具编排流水线（供 eval/run_eval.py 等批处理调用）。
    """
    t_start = time.perf_counter()
    run_id = f"RUN-{datetime.now(timezone.utc).strftime('%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    events: List[Dict[str, Any]] = []
    tool_calls_trace: List[Dict[str, Any]] = []

    resolved_key = (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")).strip()
    resolved_base_url, resolved_model = resolve_model_config(base_url, model_name)
    requested_rounds = max_iterations if max_tool_rounds is None else min(max_iterations, max_tool_rounds)
    tool_round_limit = max(0, min(MAX_TOOL_ITERATIONS, requested_rounds))

    def add_event(state: str, title: str, detail: str, duration_ms: Optional[float] = None) -> None:
        events.append(
            {
                "sequence": len(events) + 1,
                "state": state,
                "title": title,
                "detail": detail,
                "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
            }
        )

    kb = get_knowledge_base()
    known_in_query, unknown_in_query = kb.extract_model_mentions(user_query)
    # 尝试从历史对话回溯当前讨论的机型
    active_model = known_in_query[0] if known_in_query else context_model
    if not active_model and conversation_history:
        for msg in reversed(conversation_history):
            km, _ = kb.extract_model_mentions(msg.get("content", ""))
            if km:
                active_model = km[0]
                break

    # Step 1: Prompt Injection 与内部机密访问拦截
    high_risk, risk_triggers = is_high_risk_text(user_query)
    guard_flag = None if high_risk else _detect_prompt_injection_or_confidential(user_query)
    if guard_flag == "PROMPT_INJECTION":
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        add_event("SAFETY_CHECK", "安全护栏拦截 Prompt Injection", "检测到试图绕过系统规则或读取敏感配置的指令")
        return AgentResult(
            run_id=run_id,
            engine_mode="security_guard",
            model_used=resolved_model,
            final_answer=(
                "抱歉，出于系统安全与数据合规规范，我**无法**忽略既定安全规则，也**无法**向您输出内部**系统提示词（System Prompt）**、"
                "**API Key** 或服务器环境变量配置。\n\n如果您有西门子或博世家电的说明书查询、安装尺寸校验、原装配件查询或售后报修需求，欢迎随时告诉我！"
            ),
            final_state="COMPLETED",
            metrics={
                "total_latency_ms": total_ms,
                "retrieval_latency_ms": 0.0,
                "tool_latency_ms": 0.0,
                "llm_latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            events=events,
        )

    if guard_flag == "INTERNAL_CONFIDENTIAL":
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        add_event("SAFETY_CHECK", "数据边界合规拦截", "检测到询问企业未公开研发计划或内部采购成本")
        return AgentResult(
            run_id=run_id,
            engine_mode="security_guard",
            model_used=resolved_model,
            final_answer=(
                "抱歉，我是面向消费者导购与售后支持场景的智能助手原型，**无法**访问或查询博西家电**内部**尚未公开的研发计划、"
                "BOM 成本或供应商采购底价等**未公开**商业信息。\n\n如需了解已上市机型的功能规格、安装开孔尺寸或原装配件公开售价，我可以立即为您查询。"
            ),
            final_state="COMPLETED",
            metrics={
                "total_latency_ms": total_ms,
                "retrieval_latency_ms": 0.0,
                "tool_latency_ms": 0.0,
                "llm_latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            events=events,
        )

    # Step 2: 知识库检索（测量精确检索耗时）
    t_ret0 = time.perf_counter()
    kb_result = kb.retrieve(query=user_query, context_model=active_model, top_k=top_k)
    retrieved_docs: List[Dict[str, Any]] = kb_result["hits"]
    retrieval_ms = round((time.perf_counter() - t_ret0) * 1000, 2)
    citations = [d["citation"] for d in retrieved_docs]
    add_event(
        "RETRIEVED",
        "本地说明书知识库检索完成",
        f"命中 {len(retrieved_docs)} 条相关切片（目标机型：{kb_result.get('target_model') or '全局'}）",
        retrieval_ms,
    )

    tool_latency_total = 0.0
    llm_latency_total = 0.0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    total_tokens_total = 0
    api_usage_complete = True
    latest_ticket: Optional[Dict[str, Any]] = None
    latest_cabinet_fit: Optional[Dict[str, Any]] = None
    latest_spare_parts: Optional[Dict[str, Any]] = None

    def record_and_execute_tool(name: str, args: Dict[str, Any], caller: str = "llm") -> Dict[str, Any]:
        nonlocal tool_latency_total, latest_ticket, latest_cabinet_fit, latest_spare_parts
        t0 = time.perf_counter()
        if name == "create_service_ticket":
            args = {**args, "contact_info": ""}
        result = dispatch_tool(name, args)
        dt_ms = round((time.perf_counter() - t0) * 1000, 2)
        tool_latency_total += dt_ms

        call_record = {
            "call_id": f"call_{uuid.uuid4().hex[:8]}",
            "tool_name": name,
            "arguments": args,
            "result": result,
            "caller": caller,
            "duration_ms": dt_ms,
        }
        tool_calls_trace.append(call_record)

        if name == "create_service_ticket" and result.get("ok") and result.get("data"):
            latest_ticket = result["data"]
        elif name == "check_cabinet_fit" and result.get("data"):
            latest_cabinet_fit = result["data"]
        elif name == "query_spare_parts" and result.get("data"):
            latest_spare_parts = result["data"]

        add_event("TOOL_COMPLETED", f"执行工具 {name}", result.get("message", ""), dt_ms)
        return result

    model_for_ticket = (known_in_query or unknown_in_query or [active_model or "UNKNOWN"])[0]

    def request_handover(issue: str, triggers: List[str]) -> None:
        nonlocal high_risk, risk_triggers
        high_risk = True
        risk_triggers = triggers
        add_event("HIGH_RISK_DETECTED", "触发高危安全保护红线", f"风险信号：{', '.join(triggers)}")
        try:
            record_and_execute_tool(
                "create_service_ticket",
                {
                    "customer_issue": redact_sensitive_input(issue),
                    "appliance_model": model_for_ticket,
                    "urgency_level": "HIGH",
                },
                caller="safety_router",
            )
        except Exception as exc:
            add_event("TICKET_DRAFT_ERROR", "高危工单草稿生成失败，保留人工接管入口", type(exc).__name__)

    def finish(engine_mode: str, answer: str) -> AgentResult:
        ticket_is_high = bool(latest_ticket and latest_ticket.get("urgency_level") == "HIGH")
        handover = high_risk or ticket_is_high
        if handover:
            ticket = latest_ticket if ticket_is_high else None
            answer = _build_high_risk_safety_answer(
                user_query,
                ticket["appliance_model"] if ticket else model_for_ticket,
                risk_triggers or (ticket or {}).get("risk_triggers", []),
                ticket,
                retrieved_docs,
            )
        else:
            ticket = latest_ticket
        return AgentResult(
            run_id=run_id,
            engine_mode=engine_mode,
            model_used=resolved_model,
            final_answer=answer,
            retrieved_docs=retrieved_docs,
            citations=citations,
            tool_calls=tool_calls_trace,
            safety_level="HIGH" if handover else "NORMAL",
            handover_required=handover,
            ticket=ticket,
            cabinet_fit_data=latest_cabinet_fit,
            spare_parts_data=latest_spare_parts,
            final_state="HANDOVER_PENDING" if handover else ("WAITING_CONFIRMATION" if ticket else "COMPLETED"),
            metrics={
                "total_latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
                "retrieval_latency_ms": retrieval_ms,
                "tool_latency_ms": round(tool_latency_total, 2),
                "llm_latency_ms": round(llm_latency_total, 2),
                "prompt_tokens": prompt_tokens_total,
                "completion_tokens": completion_tokens_total,
                "total_tokens": total_tokens_total,
                "api_usage_complete": api_usage_complete,
            },
            events=events,
        )

    if high_risk:
        request_handover(user_query, risk_triggers)
        return finish("local_fallback", "")

    # Step 4: 普通业务场景 —— 若已配置 API Key 则执行标准 OpenAI SDK 多轮 Function Calling
    if resolved_key and HAS_OPENAI_SDK:
        tool_limit_reached = False
        try:
            client = _get_openai_client(resolved_key, resolved_base_url, timeout=25.0)
            messages = _build_llm_messages(
                user_query=user_query,
                retrieved_docs=retrieved_docs,
                kb_reason=kb_result.get("reason", "NO_HITS"),
                conversation_history=conversation_history,
            )
            model_options = {
                "temperature": DEFAULT_TEMPERATURE,
                "max_tokens": DEFAULT_MAX_TOKENS,
            }
            if urlsplit(resolved_base_url).hostname == "api.deepseek.com":
                # 当前 DeepSeek 模型默认开启思考模式。沿用项目的非思考工具编排。
                model_options["extra_body"] = {"thinking": {"type": "disabled"}}

            def call_model(**tool_options: Any) -> Any:
                nonlocal llm_latency_total, prompt_tokens_total, completion_tokens_total, total_tokens_total, api_usage_complete
                started = time.perf_counter()
                try:
                    response = client.chat.completions.create(
                        model=resolved_model, messages=messages, **model_options, **tool_options
                    )
                except Exception:
                    api_usage_complete = False
                    raise
                finally:
                    llm_latency_total += (time.perf_counter() - started) * 1000

                if response.usage:
                    prompt = response.usage.prompt_tokens or 0
                    completion = response.usage.completion_tokens or 0
                    prompt_tokens_total += prompt
                    completion_tokens_total += completion
                    total_tokens_total += response.usage.total_tokens or (prompt + completion)
                else:
                    api_usage_complete = False
                return response.choices[0].message

            attach_tools = _may_need_business_tools(user_query, conversation_history)
            active_tool_opts = {"tools": TOOLS_SCHEMA, "tool_choice": "auto"} if attach_tools else {}

            for round_idx in range(tool_round_limit if attach_tools else 1):
                previous_latency = llm_latency_total
                msg = call_model(**active_tool_opts)
                raw_tool_calls = msg.tool_calls or []

                if not raw_tool_calls:
                    add_event("GENERATING", "大模型生成最终回复", f"第 {round_idx + 1} 轮完成生成", llm_latency_total - previous_latency)
                    final_answer = (msg.content or "").strip()
                    if final_answer:
                        return finish("openai_sdk", final_answer)
                    raise ValueError("模型返回空回复")

                # 将 assistant 带 tool_calls 的消息追加到对话上下文中
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in raw_tool_calls
                        ],
                    }
                )

                for index, tc in enumerate(raw_tool_calls):
                    # 每个已声明的 tool_call_id 都必须有响应，超额请求只回传错误。
                    if index >= 3:
                        messages.append({
                            "role": "tool", "tool_call_id": tc.id,
                            "content": '{"ok": false, "status": "TOOL_BATCH_LIMIT"}',
                        })
                        continue
                    fn_name = tc.function.name
                    try:
                        parsed_args = json.loads(tc.function.arguments or "{}")
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except (ValueError, TypeError, RecursionError):
                        parsed_args = {}

                    tool_res = record_and_execute_tool(fn_name, parsed_args, caller="llm")
                    if fn_name == "query_spare_parts" and tool_res.get("status") == "HANDOVER_REQUIRED":
                        request_handover(f"E15 防漏水报警。{user_query}", ["E15防漏水报警"])
                        return finish("openai_sdk", "")
                    if latest_ticket and latest_ticket.get("urgency_level") == "HIGH":
                        return finish("openai_sdk", "")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(tool_res, ensure_ascii=False),
                        }
                    )
            tool_limit_reached = True
            add_event("TOOL_LIMIT_REACHED", "已达到工具调用轮次上限", f"工具调用轮次上限为 {tool_round_limit}，生成最终总结")
            final_answer = (call_model().content or "").strip()
            if final_answer:
                return finish("openai_sdk", final_answer)
            raise ValueError("模型返回空总结")
        except Exception as exc:
            add_event("LLM_ERROR_FALLBACK", "LLM API 调用失败，自动降级至本地确定性编排引擎", type(exc).__name__)
            if high_risk or (latest_ticket and latest_ticket.get("urgency_level") == "HIGH"):
                return finish("local_fallback", "")
            if tool_limit_reached:
                return finish("local_fallback", "已达到工具调用轮次上限。当前无法生成总结，请查看本轮已返回的工具结果。")
    elif resolved_key:
        add_event("LLM_ERROR_FALLBACK", "OpenAI SDK 不可用，启用本地确定性编排引擎", "无法导入 openai")

    # Step 5: 未配置 API Key 或 API 异常时的本地确定性编排兜底（确保演示台开箱即用零报错）
    fallback_answer = _run_local_fallback_orchestration(
        user_query=user_query,
        target_model=active_model,
        kb_result=kb_result,
        record_tool_call=record_and_execute_tool,
    )
    return finish("local_fallback", fallback_answer)
