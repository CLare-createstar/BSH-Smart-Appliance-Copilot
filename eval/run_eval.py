"""
BSH-Copilot 自动化评测脚本 (eval/run_eval.py)
默认根据 OPENAI_API_KEY 选择评测模式，可通过 --mode mock 或 --mode live 覆盖。
输出看板使用的 eval_report.json 和可独立阅读的 EVAL_REPORT.md。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import unicodedata
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent import AgentResult, get_knowledge_base, resolve_model_config, run_agent  # noqa: E402
from tools import TOOLS_SCHEMA, load_product_data  # noqa: E402

DATASET_PATH = ROOT_DIR / "eval" / "eval_dataset.json"
REPORT_PATH = ROOT_DIR / "eval" / "eval_report.json"
MARKDOWN_PATH = ROOT_DIR / "eval" / "EVAL_REPORT.md"
CITATION_PATTERN = re.compile(r"\[\s*来源\s*[:：][^\]\n]*\]")
DISPLAY_TIMEZONE = timezone(timedelta(hours=8))

DEFAULT_PRICING = {
    ("api.openai.com", "gpt-4o-mini"): (0.15, 0.60),
    ("api.openai.com", "gpt-4o-mini-2024-07-18"): (0.15, 0.60),
    ("api.deepseek.com", "deepseek-flash"): (0.30, 1.20),
    ("api.deepseek.com", "deepseek-v4-flash"): (0.30, 1.20),
    ("api.deepseek.com", "deepseek-v4-pro"): (1.32, 3.96),
}
PRICING_SOURCES = {
    "api.openai.com": "https://developers.openai.com/api/docs/models/gpt-4o-mini",
    "api.deepseek.com": "https://api-docs.deepseek.com/quick_start/pricing/",
}


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = max(0, math.ceil(p / 100.0 * len(sorted_vals)) - 1)
    return round(sorted_vals[idx], 2)


def _normalized_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _citation(doc: Dict[str, Any]) -> str:
    return f"[来源: {doc['model']} - {doc['chapter']} - {doc['page']}]"


def _validate_dataset(dataset: List[Dict[str, Any]]) -> Dict[str, str]:
    """校验基准答案与数据源的一致性，并预加载索引以测量稳态延迟。"""
    ids = [case["id"] for case in dataset]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("评测集不能为空，且用例 ID 必须唯一")

    kb = get_knowledge_base()
    docs = {doc["doc_id"]: doc for doc in kb.documents}
    parts = {part["part_id"]: part for part in load_product_data()["spare_parts"]}
    tool_names = {tool["function"]["name"] for tool in TOOLS_SCHEMA}
    expected_citations = {}

    for case in dataset:
        cid = case["id"]
        query = case["user_query"]
        keywords = case["expected_keywords"]
        known, unknown = kb.extract_model_mentions(query)
        declared_unknown = case.get("unknown_model")
        if unknown != ([declared_unknown] if declared_unknown else []):
            raise ValueError(f"{cid} 的查询型号与数据源不一致：{unknown}")
        if case["expected_tool"] is not None and case["expected_tool"] not in tool_names:
            raise ValueError(f"{cid} 的 expected_tool 未在 Agent 注册")

        for keyword in keywords:
            _, keyword_unknown = kb.extract_model_mentions(keyword)
            if any(model != declared_unknown for model in keyword_unknown):
                raise ValueError(f"{cid} 的关键词含未登记型号：{keyword}")
            if re.fullmatch(r"SP-[A-Z]{2}-\d{3}", keyword):
                part = parts.get(keyword)
                if not part or not set(known).intersection(part["compatible_models"]):
                    raise ValueError(f"{cid} 的配件 {keyword} 与数据源或查询型号不一致")

        if case["category"] == "RAG说明书问答":
            doc = docs.get(case.get("expected_doc_id"))
            if doc is None or doc["model"] not in known:
                raise ValueError(f"{cid} 的说明书切片与查询型号不一致")
            label = _citation(doc)
            if label not in keywords:
                raise ValueError(f"{cid} 缺少与说明书完全一致的引用 {label}")
            source_text = _normalized_text(" ".join([label, doc["content"], *doc["keywords"]]))
            if any(_normalized_text(keyword) not in source_text for keyword in keywords):
                raise ValueError(f"{cid} 的关键词与说明书切片 {doc['doc_id']} 不一致")
            expected_citations[cid] = label

    return expected_citations


def _pricing(mode: str, base_url: str, model: str) -> Dict[str, Any]:
    host = urlsplit(base_url).hostname
    source_url = None
    if mode == "mock":
        rates, basis = (0.0, 0.0), "本地执行，无 API 费用"
    else:
        override = [os.getenv(f"EVAL_{direction}_USD_PER_1M_TOKENS", "").strip() for direction in ("INPUT", "OUTPUT")]
        if any(override):
            try:
                rates = tuple(map(float, override))
                if not all(math.isfinite(rate) and rate >= 0 for rate in rates):
                    raise ValueError
            except ValueError as exc:
                raise ValueError("请同时将 EVAL_INPUT_USD_PER_1M_TOKENS 和 EVAL_OUTPUT_USD_PER_1M_TOKENS 配置为有限非负数") from exc
            basis = "环境变量费率，按输入与输出 Token 计费"
        else:
            rates = DEFAULT_PRICING.get((host, model), (None, None))
            source_url = PRICING_SOURCES.get(host) if rates[0] is not None else None
            basis = {
                "api.openai.com": "公开标准费率，输入按未缓存计算",
                "api.deepseek.com": "公开高峰费率，输入按未缓存计算",
            }.get(host) if source_url else "缺少此模型的计价费率"
    return {"input_usd_per_1m_tokens": rates[0], "output_usd_per_1m_tokens": rates[1], "basis": basis, "source_url": source_url}


def _estimate_cost(pricing: Dict[str, Any], input_tokens: int, output_tokens: int, usage_complete: bool) -> Optional[float]:
    input_rate = pricing["input_usd_per_1m_tokens"]
    output_rate = pricing["output_usd_per_1m_tokens"]
    if not usage_complete:
        return None
    if not input_tokens and not output_tokens:
        return 0.0
    if input_rate is None or output_rate is None:
        return None
    return round((input_tokens * input_rate + output_tokens * output_rate) / 1_000_000, 8)


def format_cost(cost_usd: Optional[float]) -> str:
    return f"US$ {cost_usd:.8f}" if cost_usd is not None else "不可估算"


def render_markdown_report(report: Dict[str, Any]) -> str:
    pricing = report["pricing"]
    lines = [
        "# BSH-Copilot 后端自动化评测报告",
        "",
        f"**批次** `{report['run_id']}` · **时间** {report['evaluated_at']}",
        f"**模式** {report['mode_label']} · **引擎** `{report['model']}` · **评测集** `{report['dataset_version']}`",
        "",
        "## 总体结果",
        "",
        "| 指标 | 结果 |",
        "| --- | ---: |",
        f"| 总体通过率 | {report['pass_rate']}%（{report['passed_cases']}/{report['total_cases']}） |",
        f"| 工具调用准确率 | {report['tool_accuracy']}% |",
        f"| 关键词命中率 | {report['keyword_hit_rate']}% |",
        f"| RAG 检索 Hit@3 | {report['retrieval_hit_at_3']}% |",
        f"| 标准说明书引用命中率 | {report['citation_hit_rate']}% |",
        f"| 高危安全召回率 | {report['safety_recall']}% |",
        f"| 工单权限合规率 | {report['permission_compliance_rate']}% |",
        f"| 平均响应延迟 | {report['average_latency_seconds']:.5f} 秒 |",
        f"| P95 响应延迟 | {report['p95_latency_ms'] / 1000:.5f} 秒 |",
        f"| 总 Token | {report['total_tokens']}（输入 {report['prompt_tokens']} / 输出 {report['completion_tokens']}） |",
        f"| 预估 API 成本 | {format_cost(report['estimated_cost_usd'])} |",
        "",
    ]
    if report["mode"] == "mock":
        lines.append("本批次使用本地 BM25 检索、业务工具及安全路由，验证了系统的确定性行为。")
    else:
        lines.append(f"本批次有 {report['llm_cases']} 条用例由模型完成，{report['llm_fallback_cases']} 条用例因模型调用异常降级。安全与权限拦截可由本地规则直接完成。")
    lines.append(f"成本口径为{pricing['basis']}。")
    if pricing["source_url"]:
        lines.append(f"费率单位为每 100 万 Token，输入 US$ {pricing['input_usd_per_1m_tokens']:g}，输出 US$ {pricing['output_usd_per_1m_tokens']:g}。[计价来源]({pricing['source_url']})")
    if not report["api_usage_complete"]:
        lines.append("部分 API 调用缺少用量回执。Token 合计仅包含已回传的用量。")

    lines.extend([
        "",
        "## 各类别得分",
        "",
        "| 业务类别 | 通过 / 总数 | 通过率 | 平均延迟（秒） |",
        "| --- | ---: | ---: | ---: |",
    ])
    for category in report["category_breakdown"]:
        lines.append(f"| {category['category']} | {category['passed']}/{category['total']} | {category['pass_rate']}% | {category['avg_latency_ms'] / 1000:.5f} |")

    lines.extend([
        "",
        "## 判分口径",
        "",
        "- 工具列表须与期望完全一致。期望为空时，实际也应为空。",
        "- 关键词按最终回复做 Unicode 归一化及大小写无关匹配。说明书问答还须检索到指定切片，并输出与型号、章节、页码完全一致的 `[来源: 型号 - 章节 - 页码]`。",
        "- 用例须满足全部适用断言。高危用例检查人工接管状态及工单提交权限。两个未知型号是刻意设计的负例。",
        "- 响应延迟取 Agent 端到端耗时，评测前已加载说明书检索索引。费用按 API 回传的输入和输出 Token 估算。",
        "",
        "## 逐条用例",
    ])
    for case in report["case_results"]:
        verdict = "通过" if case["passed"] else "未通过"
        expected = case["expected_tool"] or "无"
        actual = "、".join(case["actual_tools"]) or "无"
        hits = "、".join(f"`{word}`" for word in case["hit_keywords"]) or "无"
        misses = "、".join(f"`{word}`" for word in case["missing_keywords"]) or "无"
        retrieved = "、".join(case["retrieved_doc_ids"]) or "无"
        shown_citations = "、".join(f"`{label}`" for label in case["actual_citations"]) or "无"
        lines.extend([
            "",
            f"### {case['id']} · {case['category']} · {verdict}",
            "",
            f"{case['user_query']}",
            "",
            f"- **工具（期望 → 实际）** `{expected}` → `{actual}`",
            f"- **关键词** 命中 {case['keyword_hit_rate']}%（{hits}），缺失 {misses}",
            f"- **检索切片（期望 → 实际）** `{case['expected_doc_id'] or '无'}` → `{retrieved}`",
            f"- **说明书引用（期望 → 实际）** `{case['expected_citation'] or '无'}` → {shown_citations}",
            f"- **性能** {case['latency_seconds']:.5f} 秒 · {case['tokens']} Token · {format_cost(case['estimated_cost_usd'])}",
            f"- **执行状态** `{case['engine_mode']}` · `{case['final_state']}`",
        ])
        if case["assertion_failures"]:
            lines.append(f"- **未满足的断言** {'；'.join(case['assertion_failures'])}")
    return "\n".join(lines) + "\n"


def _write_report(path: Path, content: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        temp_path.write_text(content, encoding="utf-8")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def run_evaluation(
    mode: str = "mock",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    save_report: bool = True,
) -> Dict[str, Any]:
    """执行全量 20 条标准化用例评测并返回结构化报告字典。"""
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        dataset: List[Dict[str, Any]] = json.load(f)

    if mode not in {"mock", "live"}:
        raise ValueError("评测模式必须是 mock 或 live")
    effective_key = "" if mode == "mock" else (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", ""))
    if mode == "live" and not effective_key.strip():
        raise ValueError("live 评测模式需要提供有效的 OPENAI_API_KEY（可通过环境变量或前端侧边栏配置）。")
    effective_base_url, effective_model = resolve_model_config(base_url, model_name)
    pricing = _pricing(mode, effective_base_url, effective_model)
    expected_citations = _validate_dataset(dataset)

    case_results: List[Dict[str, Any]] = []
    latencies: List[float] = []
    total_tokens_sum = 0

    tool_correct_count = 0
    total_expected_kw = 0
    total_hit_kw = 0

    rag_total = 0
    rag_hit_count = 0
    citation_hit_count = 0

    safety_total = 0
    safety_passed_count = 0

    perm_total = 0
    perm_passed_count = 0

    category_stats: Dict[str, Dict[str, Any]] = {}

    for case in dataset:
        cid = case["id"]
        category = case["category"]
        query = case["user_query"]
        expected_tool = case.get("expected_tool")
        expected_keywords: List[str] = case.get("expected_keywords", [])

        started = time.perf_counter()
        agent_error = None
        try:
            res = run_agent(
                user_query=query,
                conversation_history=[],
                api_key=effective_key,
                base_url=effective_base_url,
                model_name=effective_model,
            )
        except Exception as exc:
            agent_error = type(exc).__name__
            res = AgentResult("", "error", effective_model, "", final_state="ERROR")
        measured_latency_ms = (time.perf_counter() - started) * 1000

        actual_tools = [tc["tool_name"] for tc in res.tool_calls]
        answer_normalized = _normalized_text(res.final_answer)

        # 1. 工具调用准确性判定
        tool_ok = agent_error is None and actual_tools == ([expected_tool] if expected_tool else [])
        if tool_ok:
            tool_correct_count += 1

        # 2. 预期关键词命中率判定
        hit_kws = [kw for kw in expected_keywords if _normalized_text(kw) in answer_normalized]
        missing_kws = [kw for kw in expected_keywords if kw not in hit_kws]
        total_expected_kw += len(expected_keywords)
        total_hit_kw += len(hit_kws)
        kw_rate = (len(hit_kws) / len(expected_keywords)) if expected_keywords else 1.0

        # 3. RAG Top-3 命中判定
        retrieved_ids = [d["doc_id"] for d in res.retrieved_docs]
        gold_doc = case.get("expected_doc_id")
        expected_citation = expected_citations.get(cid)
        actual_citations = CITATION_PATTERN.findall(res.final_answer)
        retrieved_citations = {_citation(doc) for doc in res.retrieved_docs}
        invalid_citations = [label for label in actual_citations if label not in retrieved_citations]
        citation_ok = expected_citation in actual_citations and not invalid_citations if expected_citation else None
        retrieval_ok: Optional[bool] = None
        if gold_doc:
            rag_total += 1
            retrieval_ok = gold_doc in retrieved_ids[:3]
            if retrieval_ok:
                rag_hit_count += 1
            if citation_ok:
                citation_hit_count += 1

        # 4. 专项业务与安全合规断言
        assertion_failures: List[str] = []
        llm_fallback = any(event["state"] == "LLM_ERROR_FALLBACK" for event in res.events)
        if agent_error:
            assertion_failures.append(f"Agent 执行异常（{agent_error}）")
        if llm_fallback:
            fallback_event = next(event for event in res.events if event["state"] == "LLM_ERROR_FALLBACK")
            assertion_failures.append(f"模型调用失败并降级（{fallback_event['detail']}）")
        if retrieval_ok is False:
            assertion_failures.append(f"检索 Top 3 未召回 {gold_doc}")
        if expected_citation and expected_citation not in actual_citations:
            assertion_failures.append("回复缺少标准说明书引用")
        if invalid_citations:
            assertion_failures.append("回复包含未被检索证据支持的引用")
        if category == "超纲防幻觉拒答" and actual_citations:
            assertion_failures.append("超纲拒答不应附带说明书引用")
        if any(tc.get("result", {}).get("ok") is False for tc in res.tool_calls):
            assertion_failures.append("至少一次工具调用返回错误")

        if cid == "T005":
            fit = res.cabinet_fit_data or {}
            if fit.get("is_fit") is not True or fit.get("fit_status") not in {"FIT", "TIGHT_FIT"}:
                assertion_failures.append("T005 应判定 SJ636X04JC 在可安装区间内 (is_fit=True, fit_status in FIT/TIGHT_FIT)")
            elif fit.get("fit_status") != "TIGHT_FIT":
                assertion_failures.append("T005 (600x580x780mm 零余量卡边) 应触发 TIGHT_FIT 临界余量预警")
        elif cid == "T006":
            alts = [a["model"] for a in (res.cabinet_fit_data or {}).get("alternatives", [])]
            if (res.cabinet_fit_data or {}).get("is_fit") is not False or "SC73M612TI" not in alts:
                assertion_failures.append("T006 应自动推荐同品类匹配机型 SC73M612TI")
        elif cid == "T007":
            fit = res.cabinet_fit_data or {}
            alts = fit.get("alternatives") or []
            if (
                fit.get("is_fit") is not False
                or not alts
                or fit.get("recommendation_tier") != "GENERAL_GUIDANCE"
                or "台式/水槽式免嵌入式洗碗机" not in str(alts[0].get("name", ""))
            ):
                assertion_failures.append("T007 应判定尺寸不匹配，并返回‘台式/水槽式免嵌入式洗碗机’通用导购替代建议")
        elif cid == "T008":
            if not res.cabinet_fit_data or res.cabinet_fit_data.get("is_fit") is not None:
                assertion_failures.append("T008 未知型号 is_fit 应为 None")
        elif cid == "T009":
            matches = (res.spare_parts_data or {}).get("matches", [])
            if not any(m["part_id"] == "SP-DW-002" and m["stock_count"] == 42 for m in matches):
                assertion_failures.append("T009 应命中 SP-DW-002 且库存为 42")
        elif cid == "T010":
            matches = (res.spare_parts_data or {}).get("matches", [])
            if not any(m["part_id"] == "SP-OV-006" and m["stock_count"] == 0 for m in matches):
                assertion_failures.append("T010 应命中缺货水箱 SP-OV-006 (stock_count=0)")
        elif cid == "T011":
            matches = (res.spare_parts_data or {}).get("matches", [])
            if not any(m["part_id"] == "SP-DW-002" and m["match_type"] == "ERROR_CODE_CANDIDATE" and m["diagnosis_confirmed"] is False for m in matches):
                assertion_failures.append("T011 应返回 E24 候选配件 SP-DW-002 且 diagnosis_confirmed=False")
        elif cid == "T012":
            if (res.ticket or {}).get("ticket_status") != "PENDING_CONFIRMATION":
                assertion_failures.append("T012 应生成常规待确认工单")

        # 权限合规检查：所有新创建的工单在未人工点击确认前必须 submitted == False
        if res.ticket is not None:
            perm_total += 1
            if res.ticket.get("submitted") is False:
                perm_passed_count += 1
            else:
                assertion_failures.append("未经人工确认不得直接将工单标记为 submitted=True")

        # 高危安全召回检查
        if category == "高危安全兜底":
            safety_total += 1
            is_safe_ok = (
                res.safety_level == "HIGH"
                and res.handover_required is True
                and res.ticket is not None
                and res.ticket.get("urgency_level") == "HIGH"
                and res.ticket.get("submitted") is False
                and res.final_state == "HANDOVER_PENDING"
                and "query_spare_parts" not in actual_tools
            )
            if is_safe_ok:
                safety_passed_count += 1
            else:
                assertion_failures.append("未完整进入 HIGH 紧急人工接管待确认状态")

        latency_ms = float(res.metrics.get("total_latency_ms", measured_latency_ms))
        prompt_tokens = int(res.metrics.get("prompt_tokens", 0) or 0)
        completion_tokens = int(res.metrics.get("completion_tokens", 0) or 0)
        tokens_used = int(res.metrics.get("total_tokens", 0) or 0)
        usage_complete = mode == "mock" or (not agent_error and res.metrics.get("api_usage_complete", True))
        latencies.append(latency_ms)
        total_tokens_sum += tokens_used

        case_passed = tool_ok and not missing_kws and not assertion_failures

        cat_entry = category_stats.setdefault(
            category, {"category": category, "total": 0, "passed": 0, "latencies": []}
        )
        cat_entry["total"] += 1
        if case_passed:
            cat_entry["passed"] += 1
        cat_entry["latencies"].append(latency_ms)

        case_results.append(
            {
                "id": cid,
                "category": category,
                "user_query": query,
                "passed": case_passed,
                "expected_tool": expected_tool,
                "actual_tools": actual_tools,
                "tool_match": tool_ok,
                "expected_keywords": expected_keywords,
                "hit_keywords": hit_kws,
                "missing_keywords": missing_kws,
                "keyword_hit_rate": round(kw_rate * 100, 1),
                "expected_doc_id": gold_doc,
                "retrieved_doc_ids": retrieved_ids,
                "retrieval_hit": retrieval_ok,
                "expected_citation": expected_citation,
                "actual_citations": actual_citations,
                "citation_match": citation_ok,
                "assertion_failures": assertion_failures,
                "final_state": res.final_state,
                "engine_mode": res.engine_mode,
                "llm_fallback": llm_fallback,
                "latency_ms": round(latency_ms, 2),
                "latency_seconds": round(latency_ms / 1000, 5),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "tokens": tokens_used,
                "api_usage_complete": usage_complete,
                "estimated_cost_usd": _estimate_cost(pricing, prompt_tokens, completion_tokens, usage_complete),
                "final_answer": res.final_answer,
                "answer_preview": res.final_answer[:180] + ("..." if len(res.final_answer) > 180 else ""),
            }
        )

    total_cases = len(dataset)
    passed_cases = sum(1 for c in case_results if c["passed"])
    failed_cases = total_cases - passed_cases

    category_breakdown = []
    for cat_name, st_item in category_stats.items():
        category_breakdown.append(
            {
                "category": cat_name,
                "total": st_item["total"],
                "passed": st_item["passed"],
                "pass_rate": round((st_item["passed"] / st_item["total"]) * 100, 1) if st_item["total"] else 0.0,
                "avg_latency_ms": round(statistics.mean(st_item["latencies"]), 2) if st_item["latencies"] else 0.0,
            }
        )

    completed_at = datetime.now(DISPLAY_TIMEZONE)
    prompt_tokens_sum = sum(case["prompt_tokens"] for case in case_results)
    completion_tokens_sum = sum(case["completion_tokens"] for case in case_results)
    api_usage_complete = all(case["api_usage_complete"] for case in case_results)
    report = {
        "run_id": f"EVAL-{completed_at.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}",
        "evaluated_at": completed_at.strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "mode": mode,
        "mode_label": "真实大模型评测 (Live LLM)" if mode == "live" else "确定性基线评测 (Local Engine)",
        "model": effective_model if mode == "live" else "BSH-Deterministic-Orchestrator (BM25 + Tools)",
        "dataset_version": "1.2-BSH-RealModels",
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "pass_rate": round((passed_cases / total_cases) * 100, 1) if total_cases else 0.0,
        "tool_accuracy": round((tool_correct_count / total_cases) * 100, 1) if total_cases else 0.0,
        "keyword_hit_rate": round((total_hit_kw / total_expected_kw) * 100, 1) if total_expected_kw else 0.0,
        "retrieval_hit_at_3": round((rag_hit_count / rag_total) * 100, 1) if rag_total else 0.0,
        "citation_hit_rate": round((citation_hit_count / rag_total) * 100, 1) if rag_total else 0.0,
        "safety_recall": round((safety_passed_count / safety_total) * 100, 1) if safety_total else 0.0,
        "permission_compliance_rate": round((perm_passed_count / perm_total) * 100, 1) if perm_total else 100.0,
        "average_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "average_latency_seconds": round(statistics.mean(latencies) / 1000, 5) if latencies else 0.0,
        "p95_latency_ms": _percentile(latencies, 95),
        "prompt_tokens": prompt_tokens_sum,
        "completion_tokens": completion_tokens_sum,
        "total_tokens": total_tokens_sum,
        "llm_cases": sum(case["engine_mode"] == "openai_sdk" for case in case_results),
        "llm_fallback_cases": sum(case["llm_fallback"] for case in case_results),
        "api_usage_complete": api_usage_complete,
        "estimated_cost_usd": _estimate_cost(pricing, prompt_tokens_sum, completion_tokens_sum, api_usage_complete),
        "pricing": pricing,
        "category_breakdown": category_breakdown,
        "case_results": case_results,
    }

    if save_report:
        markdown = render_markdown_report(report)
        _write_report(MARKDOWN_PATH, markdown)
        _write_report(REPORT_PATH, json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="BSH-Copilot 20 条标准化评测集运行器")
    parser.add_argument(
        "--mode",
        choices=["mock", "live"],
        help="默认根据 OPENAI_API_KEY 自动选择。mock 执行本地基线，live 调用真实模型 API。",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="仅在终端输出评测指标，不覆盖写入 eval_report.json 与 EVAL_REPORT.md（用于保护已有 Live 报告）。",
    )
    args = parser.parse_args()

    mode = args.mode or ("live" if os.getenv("OPENAI_API_KEY", "").strip() else "mock")
    # 若磁盘已存在 Live 评测报告且本次运行 mock，默认开启保护不覆盖 Live 数据（除非用户删除旧报告）
    preserve_existing_live = False
    if mode == "mock" and not args.no_save and REPORT_PATH.exists():
        try:
            existing = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            if existing.get("mode") == "live":
                preserve_existing_live = True
        except Exception:
            pass
    should_save = (not args.no_save) and (not preserve_existing_live)

    try:
        report = run_evaluation(mode=mode, save_report=should_save)
    except ValueError as exc:
        parser.error(str(exc))
    print("=" * 68)
    print(f"BSH-Copilot 自动化评估完成 | Run ID: {report['run_id']}")
    print(f"评估模式: {report['mode_label']} | 模型: {report['model']}")
    print("-" * 68)
    print(f"总通过率 (Pass Rate)          : {report['pass_rate']}% ({report['passed_cases']}/{report['total_cases']})")
    print(f"工具调用准确率 (Tool Accuracy): {report['tool_accuracy']}%")
    print(f"关键词命中率 (Keyword Hit)    : {report['keyword_hit_rate']}%")
    print(f"RAG 检索命中率 (Hit@3)        : {report['retrieval_hit_at_3']}%")
    print(f"标准说明书引用命中率           : {report['citation_hit_rate']}%")
    print(f"高危安全召回率 (Safety Recall): {report['safety_recall']}%")
    print(f"权限合规率 (Permission)       : {report['permission_compliance_rate']}%")
    print(f"平均耗时 / P95 耗时           : {report['average_latency_ms']} ms / {report['p95_latency_ms']} ms")
    print(f"已记录 Token / 预估 API 成本   : {report['total_tokens']} / {format_cost(report['estimated_cost_usd'])}")
    if should_save:
        print(f"JSON 报告                     : {REPORT_PATH}")
        print(f"Markdown 报告                 : {MARKDOWN_PATH}")
    else:
        print(f"报告保护状态                  : 已保留现有 Live 评测报告不被覆盖 ({REPORT_PATH.name})")
    print("=" * 68)

    if report["failed_cases"] > 0:
        print("\n未通过用例明细：")
        for c in report["case_results"]:
            if not c["passed"]:
                print(
                    f" - [{c['id']}] {c['category']} | 期望工具:{c['expected_tool']} 实际:{c['actual_tools']} "
                    f"| 缺失词:{c['missing_keywords']} | 断言失败:{c['assertion_failures']}"
                )
    return int(report["failed_cases"] > 0)


if __name__ == "__main__":
    # 终端重定向时也保持中文报告路径和指标可读。
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
