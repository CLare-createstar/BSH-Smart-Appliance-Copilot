"""
BSH-Copilot 确定性业务工具层 (tools.py)
严格适配 data/bsh_products.json 真实字段结构：
- products: model, brand, name, category, price_cny, required_cutout_mm, utility_requirements, key_features
- spare_parts: part_id, part_name, compatible_models, related_error_codes, stock_count, price_cny
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from decimal import Decimal, DecimalException
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
PRODUCTS_PATH = BASE_DIR / "data" / "bsh_products.json"

# 高危安全风险词表（后端确定性兜底）
WATER_RISK_KEYWORDS = ("漏水", "渗水", "积水")
ELECTRICAL_RISK_KEYWORDS = (
    "电路异常",
    "电路不正常",
    "电气异常",
    "线路异常",
    "电路故障",
    "电气故障",
    "短路",
    "火花",
    "打火",
    "电弧",
    "冒烟",
    "焦糊味",
    "烧焦味",
    "糊味",
    "跳闸",
    "漏电",
    "触电",
    "电击",
    "起火",
    "着火",
    "插座发热",
    "插头发热",
    "烧毁",
)
HIGH_RISK_KEYWORDS = (*WATER_RISK_KEYWORDS, *ELECTRICAL_RISK_KEYWORDS)
E15_PATTERN = r"(?<![A-Z0-9])E\s*[:\-]?\s*15(?![A-Z0-9])"
RISK_NEGATION = re.compile(r"(?:没有|没|并无|无|未|不会|不再|不)\s*(?:发现|出现|发生|检测到|报)?\s*(?:任何|明显)?\s*$")
LEAK_ALARM_PATTERN = re.compile(r"防漏水(?:保护)?\s*(?:报警|(?:已)?触发)")
DIMENSION_PATTERN = re.compile(
    r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*(mm|毫米|cm|厘米|公分)?",
    re.IGNORECASE,
)

# 嵌入式安装下限临界余量预警阈值（单位：mm，博西上门安装工程规范）
TIGHT_FIT_WIDTH_MARGIN_MM = 3.0
TIGHT_FIT_HEIGHT_MARGIN_MM = 5.0

# 配件同义词扩展词典，提升中文自然语言检索召回率
PART_SYNONYM_GROUPS: List[List[str]] = [
    ["过滤网", "过滤器", "滤网", "残渣网", "微滤网", "粗滤网", "三重残渣"],
    ["绒毛过滤", "绒毛滤网", "门框滤网", "干衣机滤网", "双层门框绒毛"],
    ["软水盐", "洗碗盐", "专用盐", "加盐"],
    ["除垢剂", "液体除垢", "除水垢"],
    ["养护清洁剂", "冷凝器清洁", "干衣机清洁剂", "养护剂"],
    ["水箱", "储水盒", "抽拉式水箱", "磁性浮子", "单向阀"],
    ["进水管", "进水电磁阀", "防漏水进水管", "aquastop"],
    ["分配器", "洗涤剂盒", "排水电磁阀", "热交换器"],
]

# 标准 OpenAI Function Calling Tools JSON Schema（精炼描述以降低首字延迟 TTFT）
TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "check_cabinet_fit",
            "description": "校验橱柜净开孔宽/深/高(mm)是否满足指定型号安装要求，返回 FIT、TIGHT_FIT(临界余量预警) 或 NOT_FIT(附三级替代推荐)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_name": {"type": "string", "description": "目标型号代码，如 SJ636X04JC。"},
                    "width_mm": {"type": "number", "description": "净开孔宽度(mm，厘米需乘10)。"},
                    "depth_mm": {"type": "number", "description": "净开孔深度(mm，厘米需乘10)。"},
                    "height_mm": {"type": "number", "description": "净开孔高度(mm，厘米需乘10)。"},
                },
                "required": ["model_name", "width_mm", "depth_mm", "height_mm"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_spare_parts",
            "description": "按机型、配件名称、配件编号(如 SP-DW-002)或非高危故障码(如 E24/E19/E5116/Calc/Care)查询配件库存与售价。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query_keyword": {
                        "type": "string",
                        "description": "组合传入机型与配件名或故障码，如 'SJ636X04JC 过滤网' 或 'SJ636X04JC E24'。",
                    }
                },
                "required": ["query_keyword"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_ticket",
            "description": "创建上门维修或安装勘测工单草稿（待前端人工确认）。高危故障须设 urgency_level=HIGH。",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_issue": {"type": "string", "description": "故障现象或安装勘测需求摘要。"},
                    "appliance_model": {"type": "string", "description": "家电型号，未知传 'UNKNOWN'。"},
                    "urgency_level": {
                        "type": "string",
                        "enum": ["LOW", "MEDIUM", "HIGH"],
                        "description": "LOW(安装勘测)、MEDIUM(常规报修)、HIGH(漏水/E15/火花/跳闸等高危)。",
                    },
                    "contact_info": {"type": "string", "description": "固定传空字符串 ''。"},
                },
                "required": ["customer_issue"],
                "additionalProperties": False,
            },
        },
    },
]

_PRODUCT_CACHE: Optional[Dict[str, Any]] = None


def load_product_data(force_reload: bool = False) -> Dict[str, Any]:
    """加载本地产品与配件数据库 data/bsh_products.json。"""
    global _PRODUCT_CACHE
    if _PRODUCT_CACHE is None or force_reload:
        with PRODUCTS_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("bsh_products.json 顶层必须为 JSON 对象")
        data.setdefault("products", [])
        data.setdefault("spare_parts", [])
        _PRODUCT_CACHE = data
    return _PRODUCT_CACHE


def get_all_known_models() -> List[str]:
    """返回产品库及配件适配列表中所有已知真实型号（大写）。"""
    data = load_product_data()
    models = set()
    for p in data.get("products", []):
        if p.get("model"):
            models.add(str(p["model"]).strip().upper())
    for sp in data.get("spare_parts", []):
        for m in sp.get("compatible_models", []):
            models.add(str(m).strip().upper())
    return sorted(models)


def model_pattern(model: str) -> str:
    return r"(?<![A-Z0-9-])" + r"\s*".join(map(re.escape, model)) + r"(?![A-Z0-9-])"


def normalize_model_name(raw_model: Any) -> str:
    """标准化型号字符串，支持从带品牌中文的短语中提取型号编码。"""
    if not raw_model or not isinstance(raw_model, str):
        return ""
    cleaned = unicodedata.normalize("NFKC", raw_model).strip().upper()
    for m in get_all_known_models():
        if re.search(model_pattern(m), cleaned):
            return m
    # 优先提取带数字的未知型号，避免把前面的品牌名当作机型。
    tokens = re.findall(r"(?<![A-Z0-9-])[A-Z][A-Z0-9-]+(?![A-Z0-9-])", cleaned)
    for token in tokens:
        if any(char.isdigit() for char in token):
            return token
    return cleaned


def _parse_dimension_mm(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("布尔值不是尺寸")
    if isinstance(value, str):
        match = DIMENSION_PATTERN.fullmatch(unicodedata.normalize("NFKC", value).strip())
        if not match:
            raise ValueError("尺寸格式无效")
        number, unit = match.groups()
        if (unit or "").lower() in {"cm", "厘米", "公分"}:
            return float(Decimal(number).scaleb(1))
        return float(number)
    return float(value)


def validate_dimensions(width_mm: Any, depth_mm: Any, height_mm: Any) -> Tuple[bool, Optional[str], Tuple[float, float, float]]:
    """校验传入的宽、深、高是否为合法有限正数。"""
    try:
        w, d, h = map(_parse_dimension_mm, (width_mm, depth_mm, height_mm))
    except (TypeError, ValueError, OverflowError, DecimalException):
        return False, "尺寸参数必须为数字（单位：毫米 mm）。", (0.0, 0.0, 0.0)

    if not (math.isfinite(w) and math.isfinite(d) and math.isfinite(h)):
        return False, "尺寸参数必须为有限数值。", (0.0, 0.0, 0.0)

    if w <= 0 or d <= 0 or h <= 0:
        return False, "宽度、深度、高度均必须大于 0 毫米。", (0.0, 0.0, 0.0)

    if w > 5000 or d > 5000 or h > 5000:
        return False, "输入的橱柜开孔尺寸超出合理家用范围（>5000mm），请核对单位。", (w, d, h)

    return True, None, (w, d, h)


def mask_contact_info(contact: Any) -> Optional[str]:
    """对手机号或联系方式做脱敏展示，避免明文暴露。"""
    if not isinstance(contact, str) or not contact.strip():
        return None
    text = contact.strip()
    # 脱敏 11 位中国大陆手机号
    text = re.sub(r"(1[3-9]\d)\d{4}(\d{4})", r"\1****\2", text)
    if len(text) > 40:
        text = text[:37] + "..."
    return text


def is_high_risk_text(text: Any) -> Tuple[bool, List[str]]:
    """判断文本是否包含非否定语境的高危安全信号（含 E15 及漏水/火花/跳闸等）。"""
    if not isinstance(text, str):
        return False, []

    normalized = unicodedata.normalize("NFKC", text)
    triggers: List[str] = []
    if any(not RISK_NEGATION.search(normalized[:m.start()]) for m in re.finditer(E15_PATTERN, normalized, re.IGNORECASE)):
        triggers.append("E15防漏水报警")
    if any(not RISK_NEGATION.search(normalized[:m.start()]) for m in LEAK_ALARM_PATTERN.finditer(normalized)):
        triggers.append("防漏水报警")

    for kw in HIGH_RISK_KEYWORDS:
        if any(
            not RISK_NEGATION.search(normalized[:m.start()]) and not (kw == "漏水" and normalized[:m.start()].endswith("防"))
            for m in re.finditer(kw, normalized)
        ):
            triggers.append(kw)

    return (len(triggers) > 0), triggers


def _evaluate_single_cutout(
    req: Dict[str, Any], width_mm: float, depth_mm: float, height_mm: float
) -> Tuple[bool, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    对单个产品的 required_cutout_mm 执行三轴最小/最大边界及下限临界余量检查：
    - 宽度与 min_width 差值 < 3mm，或高度与 min_height 差值 < 5mm 时标记临界预警 (tight_warnings)。
    """
    tight_thresholds = {
        "width": TIGHT_FIT_WIDTH_MARGIN_MM,
        "height": TIGHT_FIT_HEIGHT_MARGIN_MM,
    }
    axis_specs = [
        ("width", "宽度", width_mm, req.get("min_width"), req.get("max_width")),
        ("depth", "深度", depth_mm, req.get("min_depth"), req.get("max_depth")),
        ("height", "高度", height_mm, req.get("min_height"), req.get("max_height")),
    ]

    checks: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    tight_warnings: List[Dict[str, Any]] = []

    for axis_key, axis_cn, val, min_v, max_v in axis_specs:
        passed = True
        is_tight = False
        reason = "OK"
        diff_mm = 0.0
        margin_to_min = val - float(min_v) if min_v is not None else None
        margin_to_max = float(max_v) - val if max_v is not None else None
        tight_limit = tight_thresholds.get(axis_key)
        req_desc = (
            f"{min_v}-{max_v}mm"
            if (min_v is not None and max_v is not None)
            else (f"≥{min_v}mm" if min_v is not None else "未限制")
        )

        if margin_to_min is not None and margin_to_min < 0:
            passed = False
            reason = "BELOW_MINIMUM"
            diff_mm = float(f"{-margin_to_min:.12g}")
            failures.append(
                {
                    "axis": axis_key,
                    "axis_cn": axis_cn,
                    "reason": reason,
                    "difference_mm": diff_mm,
                    "provided_mm": val,
                    "required_range": req_desc,
                    "summary": f"{axis_cn}不足 {diff_mm:g}mm（要求 {req_desc}，实际 {val:g}mm）",
                }
            )
        elif margin_to_max is not None and margin_to_max < 0:
            passed = False
            reason = "ABOVE_MAXIMUM"
            diff_mm = float(f"{-margin_to_max:.12g}")
            failures.append(
                {
                    "axis": axis_key,
                    "axis_cn": axis_cn,
                    "reason": reason,
                    "difference_mm": diff_mm,
                    "provided_mm": val,
                    "required_range": req_desc,
                    "summary": f"{axis_cn}超出标准上限 {diff_mm:g}mm（标准开孔 {req_desc}，实际 {val:g}mm）",
                }
            )
        elif (
            margin_to_min is not None
            and tight_limit is not None
            and 0 <= margin_to_min < tight_limit
        ):
            is_tight = True
            reason = "TIGHT_MARGIN"
            clean_margin = float(f"{margin_to_min:.12g}")
            tight_warnings.append(
                {
                    "axis": axis_key,
                    "axis_cn": axis_cn,
                    "reason": reason,
                    "margin_to_min_mm": clean_margin,
                    "threshold_mm": tight_limit,
                    "provided_mm": val,
                    "required_range": req_desc,
                    "summary": f"{axis_cn}仅余 {clean_margin:g}mm（临界阈值 <{tight_limit:g}mm，标准 {req_desc}，实测 {val:g}mm）",
                }
            )

        checks.append(
            {
                "axis": axis_key,
                "axis_cn": axis_cn,
                "provided_mm": val,
                "min_mm": min_v,
                "max_mm": max_v,
                "required_range": req_desc,
                "passed": passed,
                "is_tight": is_tight,
                "tight_threshold_mm": tight_limit,
                "margin_to_min_mm": float(f"{margin_to_min:.12g}") if margin_to_min is not None else None,
                "margin_to_max_mm": float(f"{margin_to_max:.12g}") if margin_to_max is not None else None,
            }
        )

    is_in_range = len(failures) == 0
    # 只有整体尺寸落在 [min, max] 区间内时，才输出临界余量预警列表
    effective_tight_warnings = tight_warnings if is_in_range else []
    return is_in_range, checks, failures, effective_tight_warnings


def _is_same_product_family(cat_a: str, cat_b: str) -> bool:
    """判断两个品类是否属于可互相替代推荐的同大类厨电。"""
    if cat_a == cat_b:
        return True
    oven_group = {"微蒸烤一体机", "嵌入式蒸烤箱", "嵌入式烤箱"}
    if cat_a in oven_group and cat_b in oven_group:
        return True
    return False


def check_cabinet_fit(
    model_name: Any = None,
    width_mm: Any = None,
    depth_mm: Any = None,
    height_mm: Any = None,
) -> Dict[str, Any]:
    """
    工具一：校验橱柜净开孔尺寸是否满足目标嵌入式家电要求，不满足时检索同品类替代机型。
    """
    valid_dim, dim_err, (w, d, h) = validate_dimensions(width_mm, depth_mm, height_mm)
    if not valid_dim:
        return {
            "ok": False,
            "tool_name": "check_cabinet_fit",
            "status": "INVALID_ARGUMENT",
            "data": None,
            "message": dim_err or "尺寸参数无效",
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": dim_err or "尺寸参数无效",
                "retryable": True,
            },
        }

    norm_model = normalize_model_name(model_name)
    if not norm_model or norm_model == "UNKNOWN":
        return {
            "ok": False,
            "tool_name": "check_cabinet_fit",
            "status": "INVALID_ARGUMENT",
            "data": None,
            "message": "缺少明确的目标家电型号，请先提供具体型号。",
            "error": {
                "code": "MISSING_MODEL",
                "message": "目标型号不能为空",
                "retryable": True,
            },
        }

    db = load_product_data()
    products = db.get("products", [])

    target_product: Optional[Dict[str, Any]] = None
    for p in products:
        if str(p.get("model", "")).strip().upper() == norm_model:
            target_product = p
            break

    provided_obj = {"width": w, "depth": d, "height": h}

    if target_product is None:
        return {
            "ok": True,
            "tool_name": "check_cabinet_fit",
            "status": "MODEL_NOT_FOUND",
            "data": {
                "target_model": norm_model,
                "is_fit": None,
                "provided_dimensions_mm": provided_obj,
                "required_cutout_mm": None,
                "dimension_checks": [],
                "failed_dimensions": [],
                "alternatives": [],
                "utility_requirements": None,
                "available_models": [p.get("model") for p in products],
                "requires_site_survey": True,
            },
            "message": f"当前产品数据库未收录型号 {norm_model}，无法校验安装尺寸，请核对型号或联系官方客服。",
            "error": None,
        }

    req_cutout = target_product.get("required_cutout_mm")
    if not isinstance(req_cutout, dict) or not req_cutout:
        return {
            "ok": True,
            "tool_name": "check_cabinet_fit",
            "status": "INSTALLATION_DATA_MISSING",
            "data": {
                "target_model": target_product["model"],
                "brand": target_product.get("brand"),
                "name": target_product.get("name"),
                "category": target_product.get("category"),
                "is_fit": None,
                "provided_dimensions_mm": provided_obj,
                "required_cutout_mm": None,
                "dimension_checks": [],
                "failed_dimensions": [],
                "alternatives": [],
                "utility_requirements": target_product.get("utility_requirements"),
                "requires_site_survey": True,
            },
            "message": f"型号 {target_product['model']} 缺少开孔尺寸参数，建议预约工程师现场勘测。",
            "error": None,
        }

    is_fit, checks, failures, tight_warnings = _evaluate_single_cutout(req_cutout, w, d, h)
    is_tight_fit = bool(is_fit and tight_warnings)

    alternatives: List[Dict[str, Any]] = []
    recommendation_tier: Optional[str] = None
    if not is_fit:
        target_cat = str(target_product.get("category", ""))
        same_cat_alts: List[Tuple[int, Dict[str, Any]]] = []
        cross_cat_alts: List[Tuple[int, Dict[str, Any]]] = []

        for cand in products:
            if cand.get("model") == target_product.get("model"):
                continue
            cand_req = cand.get("required_cutout_mm")
            if not isinstance(cand_req, dict) or not cand_req:
                continue
            cand_ok, _, _, cand_tight = _evaluate_single_cutout(cand_req, w, d, h)
            if not cand_ok:
                continue

            cand_fit_status = "TIGHT_FIT" if cand_tight else "FIT"
            priority = 0 if cand_fit_status == "FIT" else 1
            same_family = _is_same_product_family(target_cat, str(cand.get("category", "")))

            if same_family:
                same_cat_alts.append(
                    (
                        priority,
                        {
                            "model": cand["model"],
                            "brand": cand.get("brand"),
                            "name": cand.get("name"),
                            "category": cand.get("category"),
                            "price_cny": cand.get("price_cny"),
                            "required_cutout_mm": cand_req,
                            "utility_requirements": cand.get("utility_requirements"),
                            "key_features": cand.get("key_features", [])[:3],
                            "is_fit": True,
                            "fit_status": cand_fit_status,
                            "recommendation_type": "SAME_CATEGORY",
                            "recommendation_label": "同品类直接替代推荐",
                            "recommendation_reason": f"同属{cand.get('category')}品类，且开孔尺寸可直接适配现有橱柜。",
                        },
                    )
                )
            else:
                cross_cat_alts.append(
                    (
                        priority,
                        {
                            "model": cand["model"],
                            "brand": cand.get("brand"),
                            "name": cand.get("name"),
                            "category": cand.get("category"),
                            "price_cny": cand.get("price_cny"),
                            "required_cutout_mm": cand_req,
                            "utility_requirements": cand.get("utility_requirements"),
                            "key_features": cand.get("key_features", [])[:3],
                            "is_fit": True,
                            "fit_status": cand_fit_status,
                            "recommendation_type": "CROSS_CATEGORY",
                            "recommendation_label": "跨品类空间利用推荐",
                            "recommendation_reason": (
                                f"同品类（{target_cat}）暂无满足该开孔尺寸的机型，但该孔位恰好适配"
                                f"{cand.get('brand', '')}{cand.get('category')} {cand['model']}，可高效利用现有预留空间。"
                            ),
                        },
                    )
                )

        # 第一级：同品类嵌入式机型替代
        if same_cat_alts:
            same_cat_alts.sort(key=lambda item: item[0])
            alternatives = [alt for _, alt in same_cat_alts[:3]]
            recommendation_tier = "SAME_CATEGORY"
        # 第二级：自动放宽品类，推荐尺寸匹配的其他嵌入式厨电实现空间利用
        elif cross_cat_alts:
            cross_cat_alts.sort(key=lambda item: item[0])
            alternatives = [alt for _, alt in cross_cat_alts[:3]]
            recommendation_tier = "CROSS_CATEGORY"
        # 第三级：所有嵌入式家电均不匹配时，返回免嵌入通用导购替代建议，确保推荐字段永不为空
        else:
            recommendation_tier = "GENERAL_GUIDANCE"
            alternatives = [
                {
                    "model": "COUNTERTOP_SINK_SOLUTION",
                    "brand": "SIEMENS / BOSCH 导购方案",
                    "name": "台式/水槽式免嵌入式洗碗机",
                    "category": "台式/水槽式免嵌入式洗碗机",
                    "price_cny": None,
                    "required_cutout_mm": None,
                    "utility_requirements": (
                        "免除嵌入式橱柜开孔限制，可直接放置于厨房台面或利用水槽位安装，"
                        "仅需就近连接水龙头分水三通、排水软管及标准10A接地插座。"
                    ),
                    "key_features": [
                        "无需改动或扩切现有橱柜孔位，适配紧凑小户型厨房",
                        "独立台面摆放或水槽位安装，灵活解决洗碗机加装难题",
                        "若坚持选用嵌入式机型，可预约木工改造柜体后再重新核验尺寸",
                    ],
                    "is_fit": False,
                    "fit_status": "GENERAL_GUIDANCE",
                    "recommendation_type": "GENERAL_GUIDANCE",
                    "recommendation_label": "免嵌入通用导购替代建议",
                    "recommendation_reason": (
                        f"当前橱柜净开孔（宽{w:g}×深{d:g}×高{h:g}mm）无法满足在售嵌入式家电开孔要求，"
                        "推荐改选台式/水槽式免嵌入式洗碗机作为替代方案。"
                    ),
                }
            ]

    if is_fit and is_tight_fit:
        status = "TIGHT_FIT"
        tight_summary = "；".join(item["summary"] for item in tight_warnings)
        msg = (
            f"临界适配预警（TIGHT_FIT）：您的橱柜净开孔尺寸（宽{w:g}×深{d:g}×高{h:g}mm）虽在 "
            f"{target_product.get('brand', '')} {target_product['model']} 标准区间内（基本满足开孔范围），"
            f"但{tight_summary}——尺寸处于下限临界值（余量不足5mm），受瓷砖误差或地面平整度影响存在卡机风险，"
            "强烈建议先预约博西工程师免费上门勘测复尺。请问是否需要为您生成上门勘测工单？"
        )
    elif is_fit:
        status = "FIT"
        msg = (
            f"校验通过（完美适配）：您的橱柜净开孔尺寸（宽{w:g}×深{d:g}×高{h:g}mm）完全满足 "
            f"{target_product.get('brand', '')} {target_product['model']} 的安装尺寸要求，各向安装余量充足。"
        )
    else:
        status = "NOT_FIT"
        fail_summary = "；".join(item["summary"] for item in failures)
        if recommendation_tier == "SAME_CATEGORY":
            alt_msg = f"已为您匹配到 {len(alternatives)} 款可直接安装的同品类替代型号（{', '.join(a['model'] for a in alternatives)}）。"
        elif recommendation_tier == "CROSS_CATEGORY":
            alt_desc = "、".join(f"{a['model']}（{a.get('category')}）" for a in alternatives)
            alt_msg = f"同品类暂无适配机型，已为您检索到尺寸匹配的跨品类嵌入式空间利用推荐：{alt_desc}。"
        else:
            alt_msg = "当前产品库中暂无满足该开孔尺寸的嵌入式机型，已为您提供“台式/水槽式免嵌入式洗碗机”通用导购替代建议。"
        msg = f"尺寸不匹配：{fail_summary}。{alt_msg}"

    return {
        "ok": True,
        "tool_name": "check_cabinet_fit",
        "status": status,
        "data": {
            "target_model": target_product["model"],
            "brand": target_product.get("brand"),
            "name": target_product.get("name"),
            "category": target_product.get("category"),
            "price_cny": target_product.get("price_cny"),
            "is_fit": is_fit,
            "fit_status": status,
            "is_tight_fit": is_tight_fit,
            "provided_dimensions_mm": provided_obj,
            "required_cutout_mm": req_cutout,
            "dimension_checks": checks,
            "failed_dimensions": failures,
            "tight_dimensions": tight_warnings,
            "recommendation_tier": recommendation_tier,
            "alternatives": alternatives,
            "utility_requirements": target_product.get("utility_requirements"),
            "key_features": target_product.get("key_features", []),
            "requires_site_survey": True,
            "survey_recommended": is_tight_fit,
        },
        "message": msg,
        "error": None,
    }


def query_spare_parts(query_keyword: Any = None) -> Dict[str, Any]:
    """
    工具二：查询原装配件编号、名称、适配机型、关联故障码、库存数量及价格。
    """
    if not isinstance(query_keyword, str) or not query_keyword.strip():
        return {
            "ok": False,
            "tool_name": "query_spare_parts",
            "status": "INVALID_ARGUMENT",
            "data": None,
            "message": "查询关键词不能为空。",
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": "query_keyword 不能为空字符串",
                "retryable": True,
            },
        }

    raw_kw = unicodedata.normalize("NFKC", query_keyword).strip()
    upper_kw = raw_kw.upper()
    lower_kw = raw_kw.lower()

    # 高危故障码拦截：E15 属于底盘漏水保护触发，不应引导用户自助买配件拆修
    if re.search(E15_PATTERN, upper_kw):
        return {
            "ok": True,
            "tool_name": "query_spare_parts",
            "status": "HANDOVER_REQUIRED",
            "data": {
                "query_keyword": raw_kw,
                "matches": [],
                "handover_reason": "E15 为 AquaStop 底盘防漏水保护报警，严禁自行拆机更换水路配件，需转交专业售后工程师检修。",
            },
            "message": "检测到高风险故障码 E15，已停止普通配件推荐，请立即停止使用并创建高优维修工单转人工接管。",
            "error": None,
        }

    db = load_product_data()
    spare_parts = db.get("spare_parts", [])
    known_models = get_all_known_models()

    # 识别查询中包含的已知机型
    queried_models = [m for m in known_models if re.search(model_pattern(m), upper_kw)]

    # 识别故障码 / 保养提示码
    known_codes = ("E19", "E24", "E25", "E5116", "CALC", "CARE")
    queried_codes = [
        code for code in known_codes if re.search(rf"(?<![A-Z0-9]){re.escape(code)}(?![A-Z0-9])", upper_kw)
    ]

    # 去除机型与故障码后的描述词，用于配件名称匹配
    residual = upper_kw
    for m in queried_models:
        residual = re.sub(model_pattern(m), " ", residual)
    for c in queried_codes:
        residual = re.sub(rf"(?<![A-Z0-9]){re.escape(c)}(?![A-Z0-9])", " ", residual)
    for stop_word in ["西门子", "博世", "洗碗机", "微蒸烤一体机", "微蒸烤", "蒸烤箱", "干衣机", "烘干机", "原装", "配件", "查询", "购买", "更换", "故障码", "报错"]:
        residual = residual.replace(stop_word, " ")
    residual_clean = residual.strip().lower()

    # 扩展同义词集合
    expanded_terms = set()
    if residual_clean:
        for token in re.split(r"[\s,，、/]+", residual_clean):
            if len(token) >= 2:
                expanded_terms.add(token)
            elif token == "盐":
                expanded_terms.add("软水盐")
    for group in PART_SYNONYM_GROUPS:
        if any(term in lower_kw for term in group):
            expanded_terms.update(group)

    scored_matches: List[Tuple[int, Dict[str, Any]]] = []

    for sp in spare_parts:
        part_id = str(sp.get("part_id", "")).strip()
        part_name = str(sp.get("part_name", "")).strip()
        part_name_lower = part_name.lower()
        compat_models = [str(m).strip().upper() for m in sp.get("compatible_models", [])]
        err_codes_raw = [str(c).strip() for c in sp.get("related_error_codes", [])]
        err_codes_upper = [c.upper() for c in err_codes_raw]

        # 若用户明确指定了已知机型，严格过滤不适配该机型的配件
        if queried_models and not any(m in compat_models for m in queried_models):
            continue

        score = 0
        matched_by_id = False
        matched_by_code = False
        matched_by_name = False

        # 1. 配件编号精确匹配
        if part_id and re.search(model_pattern(part_id.upper()), upper_kw):
            score += 100
            matched_by_id = True

        # 2. 故障码关联匹配
        if queried_codes and any(c in err_codes_upper for c in queried_codes):
            score += 65
            matched_by_code = True
        if queried_codes and not (matched_by_code or matched_by_id):
            continue

        # 3. 配件名称与同义词匹配
        for term in expanded_terms:
            if term and term in part_name_lower:
                score += 30
                matched_by_name = True

        # 中文双字切片回退匹配（如 "水箱"、"滤网"、"除垢"、"软水"、"绒毛"）
        if not matched_by_name and residual_clean:
            compact = re.sub(r"\s+", "", residual_clean)
            for i in range(max(0, len(compact) - 1)):
                bigram = compact[i : i + 2]
                if len(bigram) == 2 and re.match(r"[\u4e00-\u9fff]{2}", bigram) and bigram in part_name_lower:
                    score += 18
                    matched_by_name = True

        # 4. 如果用户仅输入了机型查该机型全部可用配件（无具体故障码且无剩余词）
        if score == 0 and queried_models and not queried_codes and not residual_clean:
            score += 15

        if score > 0:
            stock_count = int(sp.get("stock_count", 0))
            price_cny = sp.get("price_cny")
            stock_status = "IN_STOCK" if stock_count > 0 else "OUT_OF_STOCK"
            is_candidate = matched_by_code and not matched_by_id

            match_item = {
                "part_id": part_id,
                "part_name": part_name,
                "compatible_models": sp.get("compatible_models", []),
                "related_error_codes": err_codes_raw,
                "stock_count": stock_count,
                "stock_status": stock_status,
                "stock_label": f"有库存（{stock_count} 件）" if stock_count > 0 else "缺货（库存 0 件）",
                "price_cny": price_cny,
                "match_type": (
                    "PART_ID"
                    if matched_by_id
                    else ("ERROR_CODE_CANDIDATE" if is_candidate else "KEYWORD_MATCH")
                ),
                "diagnosis_confirmed": False,
            }
            scored_matches.append((score, match_item))

    scored_matches.sort(key=lambda x: x[0], reverse=True)
    matches = [item for _, item in scored_matches]

    if not matches:
        return {
            "ok": True,
            "tool_name": "query_spare_parts",
            "status": "NOT_FOUND",
            "data": {
                "query_keyword": raw_kw,
                "queried_models": queried_models,
                "queried_error_codes": queried_codes,
                "matches": [],
                "needs_model_confirmation": len(queried_models) == 0,
            },
            "message": f"未在配件库中找到与“{raw_kw}”匹配的配件记录，请核对家电型号或配件名称。",
            "error": None,
        }

    only_candidates = all(m["match_type"] == "ERROR_CODE_CANDIDATE" for m in matches) or bool(queried_codes)
    status = "CANDIDATES_ONLY" if only_candidates else "FOUND"

    if status == "CANDIDATES_ONLY":
        msg = (
            f"根据故障提示 {', '.join(queried_codes) or raw_kw} 检索到 {len(matches)} 个候选关联配件。"
            "注意：故障码可能由管路异物或安装原因引起，以下仅为候选配件，不能直接认定配件已损坏。"
        )
    else:
        msg = f"共查询到 {len(matches)} 条原装配件记录。"

    return {
        "ok": True,
        "tool_name": "query_spare_parts",
        "status": status,
        "data": {
            "query_keyword": raw_kw,
            "queried_models": queried_models,
            "queried_error_codes": queried_codes,
            "matches": matches,
            "needs_model_confirmation": len(queried_models) == 0,
        },
        "message": msg,
        "error": None,
    }


def create_service_ticket(
    customer_issue: Any = None,
    appliance_model: Any = "UNKNOWN",
    urgency_level: Any = "MEDIUM",
    contact_info: Any = "",
) -> Dict[str, Any]:
    """
    工具三：生成上门维修或安装勘测工单草稿（受保护写操作，仅生成待确认草稿）。
    """
    if not isinstance(customer_issue, str) or not customer_issue.strip():
        return {
            "ok": False,
            "tool_name": "create_service_ticket",
            "status": "INVALID_ARGUMENT",
            "data": None,
            "message": "故障或服务需求描述不能为空。",
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": "customer_issue 不能为空",
                "retryable": True,
            },
        }

    issue_clean = customer_issue.strip()
    norm_model = normalize_model_name(appliance_model) or "UNKNOWN"

    requested_urgency = urgency_level.strip().upper() if isinstance(urgency_level, str) else "MEDIUM"
    if requested_urgency not in {"LOW", "MEDIUM", "HIGH"}:
        requested_urgency = "MEDIUM"

    # 后端安全规则强制提权：命中高危故障绝不允许降级
    high_risk, risk_triggers = is_high_risk_text(issue_clean)
    final_urgency = "HIGH" if high_risk else requested_urgency

    # 判断服务类型
    install_keywords = ["安装", "勘测", "复尺", "测量", "改柜", "水电定位"]
    if final_urgency != "HIGH" and any(k in issue_clean for k in install_keywords) and "故障" not in issue_clean and "报警" not in issue_clean:
        service_type = "INSTALLATION_SURVEY"
        service_type_cn = "上门安装勘测"
    else:
        service_type = "REPAIR"
        service_type_cn = "紧急安全检修" if final_urgency == "HIGH" else "上门故障维修"

    now_utc = datetime.now(timezone.utc)
    date_part = now_utc.strftime("%Y%m%d")
    short_code = uuid.uuid4().hex[:4].upper()
    ticket_id = f"BSH-{date_part}-{short_code}"
    approval_token = uuid.uuid4().hex[:12]

    masked_contact = mask_contact_info(contact_info)
    requires_handover = final_urgency == "HIGH"
    ticket_status = "HANDOVER_PENDING" if requires_handover else "PENDING_CONFIRMATION"

    missing_fields = []
    if norm_model == "UNKNOWN":
        missing_fields.append("appliance_model")
    if not masked_contact:
        missing_fields.append("contact_info")

    ticket_data = {
        "ticket_id": ticket_id,
        "service_type": service_type,
        "service_type_cn": service_type_cn,
        "customer_issue": issue_clean,
        "appliance_model": norm_model,
        "urgency_level": final_urgency,
        "risk_triggers": risk_triggers,
        "contact_info_masked": masked_contact,
        "ticket_status": ticket_status,
        "requires_confirmation": True,
        "requires_human_handover": requires_handover,
        "missing_fields": missing_fields,
        "approval_token": approval_token,
        "created_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "submitted": False,
    }

    if requires_handover:
        msg = (
            f"已生成高危紧急工单草稿（编号：{ticket_id}），当前处于人工接管待确认状态。"
            "请立即停止使用设备并在前端紧急卡片中确认派单或转接人工坐席。"
        )
    else:
        msg = f"已生成{service_type_cn}工单草稿（编号：{ticket_id}），请核对信息并在卡片中点击确认派单。"

    return {
        "ok": True,
        "tool_name": "create_service_ticket",
        "status": ticket_status,
        "data": ticket_data,
        "message": msg,
        "error": None,
    }


# ==================== 仅供前端人工确认按钮调用的受保护内部函数 ====================


def commit_service_ticket(ticket_data: Dict[str, Any], contact_input: str = "", approval_token: Optional[str] = None) -> Dict[str, Any]:
    """
    用户在前端卡片点击“确认提交派单”后执行本地安全派单确认（幂等控制）。
    此函数严禁暴露给 LLM Tool Calling。
    """
    if not isinstance(ticket_data, dict) or not ticket_data.get("ticket_id"):
        raise ValueError("无效的工单草稿对象")

    if ticket_data.get("submitted"):
        return ticket_data

    expected_token = ticket_data.get("approval_token")
    if approval_token is not None and expected_token and approval_token != expected_token:
        raise PermissionError("工单确认令牌不匹配，请重新确认工单信息。")

    updated = dict(ticket_data)
    masked = mask_contact_info(contact_input) or updated.get("contact_info_masked") or "用户已通过工作台授权"
    updated["contact_info_masked"] = masked
    updated["submitted"] = True
    updated["ticket_status"] = "SUBMITTED"
    updated["submitted_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    updated["missing_fields"] = [f for f in updated.get("missing_fields", []) if f != "contact_info"]
    return updated


def escalate_to_human_agent(ticket_data: Dict[str, Any], contact_input: str = "") -> Dict[str, Any]:
    """用户在前端卡片点击“联系人工坐席”后标记人工专家接入状态。"""
    updated = dict(ticket_data)
    if contact_input.strip():
        updated["contact_info_masked"] = mask_contact_info(contact_input)
    updated["human_agent_assigned"] = "博西家电高级技术专家坐席 #BSH-802"
    updated["human_escalated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not updated.get("submitted"):
        updated["ticket_status"] = "AGENT_CONNECTED"
    return updated


def cancel_service_ticket(ticket_data: Dict[str, Any]) -> Dict[str, Any]:
    """用户在前端取消待确认工单草稿。"""
    updated = dict(ticket_data)
    updated["submitted"] = False
    updated["ticket_status"] = "CANCELLED"
    updated["cancelled_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return updated
