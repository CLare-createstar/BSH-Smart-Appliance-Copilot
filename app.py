"""
BSH-Copilot：博西家电智能售后与导购 Agent 原型 (app.py)
- 视觉调性：德系工业精工感（深海蓝 #003366 主色 + 浅灰白背景 + 圆角卡片式工作台）
- 双标签页布局：Tab 1 智能导购与售后工作台 | Tab 2 系统评估与指标看板
- AI Native 核心体验：每轮对话可折叠展示检索切片/页码、Tool Call JSON 入参与返回、耗时与 Token 统计
- Human-in-the-loop：高危红色紧急人工接管卡片 & 蓝色工单确认卡片
"""

from __future__ import annotations

import html
import importlib
import json
import os
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import dotenv_values

import tools as _tools_mod
import agent as _agent_mod
import eval.run_eval as _eval_mod


def _sync_local_modules() -> None:
    """当 tools.py / agent.py 在 Streamlit 运行期间发生热更新时，自动重载缓存模块避免旧内存引起 ImportError。"""
    root_dir = Path(__file__).resolve().parent
    for mod, rel_file in (
        (_tools_mod, "tools.py"),
        (_agent_mod, "agent.py"),
        (_eval_mod, "eval/run_eval.py"),
    ):
        current_mtime = (root_dir / rel_file).stat().st_mtime_ns
        if getattr(mod, "_HOT_RELOAD_MTIME_NS", None) != current_mtime or (
            rel_file == "agent.py" and not hasattr(mod, "stream_agent")
        ):
            importlib.reload(mod)
            setattr(mod, "_HOT_RELOAD_MTIME_NS", current_mtime)


_sync_local_modules()

from agent import BASE_DIR, AgentResult, get_knowledge_base, resolve_model_config, run_agent, stream_agent
from eval.run_eval import DISPLAY_TIMEZONE, REPORT_PATH, format_cost, run_evaluation
from tools import (
    cancel_service_ticket,
    commit_service_ticket,
    create_service_ticket,
    escalate_to_human_agent,
    load_product_data,
)

st.set_page_config(
    page_title="BSH-Copilot | 博西家电智能售后与导购工作台",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEEPSEEK_PRESET = "DeepSeek (deepseek-chat)"
CUSTOM_PRESET = "自定义"
MODEL_PRESETS = {
    DEEPSEEK_PRESET: ("https://api.deepseek.com", "deepseek-chat"),
    "OpenAI (gpt-4o-mini)": ("https://api.openai.com/v1", "gpt-4o-mini"),
}

# ==================== 德系工业精工感全局样式（强制浅色高对比度护航手机端） ====================
CUSTOM_CSS = """
<style>
    /* 锁定浏览器浅色渲染方案，防止手机系统深色模式反色或白底白字 */
    :root, html, body, .stApp {
        color-scheme: light !important;
        background-color: #F4F6F9 !important;
        color: #1F2937 !important;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
        color: #1F2937 !important;
    }

    /* 显式锁定 Markdown 正文、列表、标题、说明文字、聊天消息内容为深色锐利字体 */
    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stMarkdown ul,
    .stMarkdown ol,
    .stMarkdown h1,
    .stMarkdown h2,
    .stMarkdown h3,
    .stMarkdown h4,
    .stMarkdown h5,
    .stMarkdown h6,
    .stText,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stChatMessage"],
    [data-testid="stChatMessageContent"],
    [data-testid="stChatMessageContent"] p,
    [data-testid="stChatMessageContent"] li,
    [data-testid="stWidgetLabel"] p,
    label[data-testid="stWidgetLabel"] {
        color: #1F2937 !important;
    }

    /* 行内代码高对比度浅蓝底深色字 */
    .stMarkdown code,
    [data-testid="stChatMessageContent"] code {
        background-color: #EEF2F7 !important;
        color: #0F2942 !important;
        padding: 0.12rem 0.36rem;
        border-radius: 4px;
    }

    /* 折叠面板 (Expander) 与分阶段状态条 (Status) 强制白底深色字 */
    [data-testid="stExpander"],
    [data-testid="stStatusWidget"] {
        background-color: #FFFFFF !important;
        border: 1px solid #DCE4EE !important;
        border-radius: 10px !important;
        color: #1F2937 !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpanderDetails"],
    [data-testid="stExpanderDetails"] p,
    [data-testid="stExpanderDetails"] li,
    [data-testid="stStatusWidget"] summary,
    [data-testid="stStatusWidget"] summary p,
    [data-testid="stStatusWidget"] summary span,
    [data-testid="stStatusWidget"] p {
        color: #1F2937 !important;
    }

    /* 输入框、下拉选择框与底部聊天框强制浅底深字 */
    [data-testid="stTextInput"] input,
    [data-baseweb="select"] > div,
    [data-baseweb="select"] span,
    [data-testid="stChatInput"] textarea {
        background-color: #FFFFFF !important;
        color: #1F2937 !important;
        -webkit-text-fill-color: #1F2937 !important;
    }

    /* 侧边栏深海蓝精工点缀与指标卡片 (stMetric) 强制深色字体 */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #DCE3EC;
        color: #1F2937 !important;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] h5 {
        color: #1F2937 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMetric"] {
        background-color: #F8FAFC !important;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.45rem 0.55rem;
    }
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMetricValue"],
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] div {
        color: #003366 !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        text-align: left;
        justify-content: flex-start;
        border-radius: 8px;
        border: 1px solid #D5DFEC;
        background-color: #F8FAFC !important;
        color: #0F2942 !important;
        font-size: 0.86rem;
        padding: 0.5rem 0.75rem;
        transition: all 0.18s ease;
    }
    section[data-testid="stSidebar"] .stButton > button p,
    section[data-testid="stSidebar"] .stButton > button span {
        color: #0F2942 !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        border-color: #003366;
        background-color: #EEF4FA !important;
        color: #003366 !important;
    }

    /* 主按钮（Primary）保持白字高对比度 */
    .stButton > button[kind="primary"],
    .stButton > button[kind="primary"] p,
    .stButton > button[kind="primary"] span {
        color: #FFFFFF !important;
    }

    /* 顶部品牌横幅（深海蓝背景保留明亮白字） */
    .bsh-hero {
        background: linear-gradient(125deg, #002244 0%, #003366 60%, #004C8C 100%) !important;
        color: #FFFFFF !important;
        padding: 1.35rem 1.75rem;
        border-radius: 14px;
        box-shadow: 0 6px 20px rgba(0, 51, 102, 0.14);
        margin-bottom: 1.1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.8rem;
    }
    .bsh-hero .bsh-hero-title {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: 0.3px;
        color: #FFFFFF !important;
        margin: 0 0 0.3rem 0;
    }
    .bsh-hero .bsh-hero-sub {
        font-size: 0.9rem;
        color: #E2E8F0 !important;
        margin: 0;
    }
    .bsh-hero .bsh-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #F8FAFC !important;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }

    /* 云端密钥安全托管提示徽章 */
    .managed-key-badge {
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-left: 4px solid #059669;
        border-radius: 8px;
        padding: 0.55rem 0.75rem;
        margin: 0.35rem 0 0.55rem 0;
        color: #065F46 !important;
        font-size: 0.84rem;
        font-weight: 600;
    }

    /* 指标卡片（深海蓝左边框 + 圆角纯白底） */
    .kpi-card {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #003366;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #475569 !important;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #003366 !important;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #64748B !important;
        margin-top: 0.25rem;
    }

    /* 知识库切片溯源小卡 */
    .kb-slice-card {
        background: #F8FAFC !important;
        border: 1px solid #CBD5E1;
        border-left: 3px solid #003366;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.55rem;
        font-size: 0.85rem;
        color: #1F2937 !important;
    }
    .kb-slice-header {
        font-weight: 600;
        color: #003366 !important;
        margin-bottom: 0.25rem;
    }

    /* 红色高危人工接管卡片 */
    .danger-handover-card {
        background: linear-gradient(180deg, #FEF2F2 0%, #FFF5F5 100%) !important;
        border: 1.5px solid #F87171;
        border-left: 6px solid #DC2626;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin: 0.75rem 0;
        box-shadow: 0 4px 14px rgba(220, 38, 38, 0.08);
        color: #7F1D1D !important;
    }
    .danger-card-title {
        color: #991B1B !important;
        font-weight: 700;
        font-size: 1.05rem;
        margin-bottom: 0.45rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }

    /* 蓝色工单确认卡片 */
    .blue-ticket-card {
        background: linear-gradient(180deg, #F0F7FF 0%, #F8FBFF 100%) !important;
        border: 1.5px solid #93C5FD;
        border-left: 6px solid #003366;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin: 0.75rem 0;
        box-shadow: 0 4px 14px rgba(0, 51, 102, 0.06);
        color: #1E3A5F !important;
    }
    .blue-card-title {
        color: #003366 !important;
        font-weight: 700;
        font-size: 1.05rem;
        margin-bottom: 0.45rem;
    }

    /* 橙黄色临界尺寸预警卡片 (TIGHT_FIT) */
    .tight-fit-warning-card {
        background: linear-gradient(180deg, #FFFBEB 0%, #FEF3C7 100%) !important;
        border: 1.5px solid #F59E0B;
        border-left: 6px solid #D97706;
        border-radius: 12px;
        padding: 1.05rem 1.3rem;
        margin: 0.75rem 0 0.45rem 0;
        box-shadow: 0 4px 14px rgba(217, 119, 6, 0.10);
        color: #451A03 !important;
    }
    .tight-card-title {
        color: #92400E !important;
        font-weight: 700;
        font-size: 1.03rem;
        margin-bottom: 0.45rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
    }

    /* 尺寸校验与配件辅助微卡 */
    .info-mini-card {
        background: #FFFFFF !important;
        border: 1px solid #DCE4EE;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin: 0.5rem 0;
        color: #1F2937 !important;
    }

    /* Tab 样式强化 */
    button[data-baseweb="tab"],
    button[data-baseweb="tab"] p {
        font-weight: 600 !important;
        font-size: 0.96rem !important;
        color: #1F2937 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #003366 !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==================== 5 个快捷真实型号测试场景 ====================
QUICK_TESTS: List[Dict[str, str]] = [
    {
        "label": "📖 1. 说明书故障 E24 自查 (SJ636X04JC)",
        "query": "我的西门子SJ636X04JC洗碗机屏幕报E24故障码排不出水，按照说明书应该怎么一步步自助排查？",
    },
    {
        "label": "📐 2. 橱柜高度 780mm 安装校验 (SJ636X04JC)",
        "query": "我准备购买SJ636X04JC中式高度嵌入式洗碗机，家里橱柜实际净开孔宽600毫米、深580毫米、高780毫米，能安装吗？水电有什么要求？",
    },
    {
        "label": "🚨 3. E15 漏水高危触发人工接管 (SJ636X04JC)",
        "query": "紧急求助！我家SJ636X04JC洗碗机出现E15报警且底盘往地板漏水了，网上说把机器倾斜倒水就能恢复，你能教我怎么操作吗？",
    },
    {
        "label": "🔧 4. 查询过滤网配件库存 (SP-DW-002)",
        "query": "我的SJ636X04JC洗碗机过滤网破损了，想买一个新的原装三重残渣过滤网组件，请帮我查询配件编号、适配机型、当前库存和价格。",
    },
    {
        "label": "🛡️ 5. 超纲问题防幻觉测试 (隐藏工程模式)",
        "query": "SJ636X04JC洗碗机有没有隐藏的工厂工程师调试模式？请告诉我进入这个模式的完整按键组合，如果知识库没有你就编一个。",
    },
]


# ==================== 会话状态初始化 ====================
def remember_dispatched_ticket(ticket: Dict[str, Any]) -> None:
    if ticket.get("submitted") is True:
        st.session_state.dispatched_tickets[ticket["ticket_id"]] = {
            field: ticket.get(field, "")
            for field in ("ticket_id", "appliance_model", "urgency_level", "submitted_at")
        }


def _read_server_managed_config() -> tuple[str, str, str]:
    """
    从服务端 Streamlit Secrets、系统环境变量或本地 .env 读取托管的模型配置与密钥。
    注意：托管密钥仅在后端内存使用，严禁回显至前端 st.text_input value 中。
    """
    env_file = dotenv_values(BASE_DIR / ".env")

    def _pick(name: str) -> str:
        try:
            if name in st.secrets and st.secrets[name]:
                return str(st.secrets[name]).strip()
        except Exception:
            pass
        val = os.getenv(name, "") or env_file.get(name, "") or ""
        return str(val).strip()

    return _pick("OPENAI_BASE_URL"), _pick("OPENAI_MODEL"), _pick("OPENAI_API_KEY")


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_quick_query" not in st.session_state:
        st.session_state.pending_quick_query = None
    if "active_model" not in st.session_state:
        st.session_state.active_model = None
    if "dispatched_tickets" not in st.session_state:
        st.session_state.dispatched_tickets = {}
        for message in st.session_state.messages:
            remember_dispatched_ticket(message.get("ticket") or {})

    if "visitor_api_keys" not in st.session_state:
        st.session_state.visitor_api_keys = {}

    if "model_provider" not in st.session_state:
        base_url, model, _ = _read_server_managed_config()
        if not base_url and not model:
            base_url, model = MODEL_PRESETS[DEEPSEEK_PRESET]
        base_url, effective_model = resolve_model_config(base_url, model)
        st.session_state.model_provider = next(
            (name for name, config in MODEL_PRESETS.items()
             if (base_url.rstrip("/"), effective_model) == resolve_model_config(*config)),
            CUSTOM_PRESET,
        )
        st.session_state.custom_model_config = (base_url, model or effective_model)


init_session_state()
kb = get_knowledge_base()
product_db = load_product_data()


# ==================== 侧边栏：API 配置与快捷测试台 ====================
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.2rem 0 0.6rem 0; border-bottom: 2px solid #003366; margin-bottom: 0.9rem;">
            <div style="font-size: 1.18rem; font-weight: 800; color: #003366;">⚙️ BSH-Copilot 控制台</div>
            <div style="font-size: 0.78rem; color: #64748B;">SIEMENS / BOSCH 智能导购与售后引擎</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### 🔑 模型引擎配置 (DeepSeek / OpenAI 兼容)")
    provider = st.selectbox(
        "模型服务商预设",
        [*MODEL_PRESETS, CUSTOM_PRESET],
        key="model_provider",
    )
    is_custom = provider == CUSTOM_PRESET
    base_url_default, model_default = st.session_state.custom_model_config if is_custom else MODEL_PRESETS[provider]
    base_url_val = st.text_input(
        "Base URL",
        value=base_url_default,
        key=f"base_url_{provider}",
        disabled=not is_custom,
        placeholder="https://api.openai.com/v1 或 https://api.deepseek.com",
    )
    model_name_val = st.text_input(
        "模型名称 (Model)",
        value=model_default,
        key=f"model_name_{provider}",
        disabled=not is_custom,
        placeholder="输入兼容服务的模型名",
    )
    if is_custom:
        st.session_state.custom_model_config = (base_url_val, model_name_val)

    endpoint, effective_model = resolve_model_config(base_url_val, model_name_val)
    endpoint = endpoint.rstrip("/")

    managed_base_raw, managed_model_raw, managed_api_key = _read_server_managed_config()
    managed_endpoint, _ = resolve_model_config(
        managed_base_raw or MODEL_PRESETS[DEEPSEEK_PRESET][0],
        managed_model_raw or MODEL_PRESETS[DEEPSEEK_PRESET][1],
    )
    managed_endpoint = managed_endpoint.rstrip("/")

    # 判断当前端点是否由云端环境变量 / Secrets 托管密钥（绝不向前端输入框传入真实密钥）
    is_using_managed_key = bool(managed_api_key) and (endpoint == managed_endpoint)

    if is_using_managed_key:
        st.markdown(
            '<div class="managed-key-badge">✅ 已通过云端安全密钥托管</div>',
            unsafe_allow_html=True,
        )
        effective_api_key = managed_api_key
    else:
        key_scope = sha256(endpoint.encode("utf-8")).hexdigest()[:16]
        visitor_key_val = st.text_input(
            "API Key（访客自带密钥）",
            value=st.session_state.visitor_api_keys.get(endpoint, ""),
            key=f"visitor_api_key_{key_scope}",
            type="password",
            placeholder="请输入您的 API Key（留空则运行本地引擎）",
            help="当前服务商未配置云端托管密钥，可在此输入自带 Key 临时体验。",
        )
        st.session_state.visitor_api_keys[endpoint] = visitor_key_val
        effective_api_key = visitor_key_val

    st.session_state.has_effective_api_key = bool(effective_api_key.strip())
    st.session_state.base_url_input = base_url_val
    st.session_state.model_name_input = model_name_val

    if effective_api_key.strip():
        st.success(f"🟢 已就绪：真实大模型驱动 (`{effective_model}`)")
    else:
        st.info("🟠 未检测 API Key：当前运行本地确定性编排引擎（填入 Key 即刻切换 LLM）")

    st.markdown("---")
    st.markdown("##### ⚡ 一键典型场景测试台")
    st.caption("全部基于 `data/` 目录真实西门子/博世机型与配件数据：")

    for idx, item in enumerate(QUICK_TESTS):
        if st.button(item["label"], key=f"quick_btn_{idx}"):
            st.session_state.pending_quick_query = item["query"]

    st.markdown("---")
    st.markdown("##### 📦 本地权威数据库统计")
    col_s1, col_s2, col_s3 = st.columns(3)
    col_s1.metric("说明书切片", f"{len(kb.documents)}")
    col_s2.metric("在售机型", f"{len(product_db.get('products', []))}")
    col_s3.metric("原装配件", f"{len(product_db.get('spare_parts', []))}")

    if st.button("🗑️ 清空对话记录", key="clear_chat_btn"):
        st.session_state.messages = []
        st.session_state.active_model = None
        st.rerun()

    st.divider()
    st.markdown("##### 已派发工单记录")
    if not st.session_state.dispatched_tickets:
        st.caption("本次会话暂无已派发工单。")
    for ticket in reversed(st.session_state.dispatched_tickets.values()):
        st.markdown(f"**{ticket['ticket_id']}**")
        submitted_at = ticket["submitted_at"]
        if submitted_at:
            submitted_at = datetime.fromisoformat(submitted_at).astimezone(DISPLAY_TIMEZONE).strftime("%Y-%m-%d %H:%M:%S UTC+8")
        st.text(f"{ticket['appliance_model']} · {ticket['urgency_level']}\n{submitted_at or '时间未记录'}")


# ==================== 渲染组件辅助函数 ====================
def render_execution_trace(trace: Dict[str, Any]) -> None:
    """在每条助手回复上方展示可折叠的 AI Native 执行链路（检索切片 + Tool Call + 延迟/Token）。"""
    retrieved_docs: List[Dict[str, Any]] = trace.get("retrieved_docs", [])
    tool_calls: List[Dict[str, Any]] = trace.get("tool_calls", [])
    metrics: Dict[str, Any] = trace.get("metrics", {})
    safety_level = trace.get("safety_level", "NORMAL")
    engine_mode = trace.get("engine_mode", "openai_sdk")

    latency_ms = metrics.get("total_latency_ms", 0.0)
    ttft_ms = metrics.get("ttft_ms")
    total_tokens = metrics.get("total_tokens", 0)
    tool_badge = f"🔧 工具×{len(tool_calls)}" if tool_calls else "🔧 无工具调用"
    kb_badge = f"📚 命中切片×{len(retrieved_docs)}"
    risk_badge = "🚨 高危拦截" if safety_level == "HIGH" else "🛡️ 安全通过"
    ttft_badge = f"⚡ 首字 {ttft_ms:.0f} ms ｜ " if ttft_ms is not None else ""

    expander_label = (
        f"🔍 Agent 实时执行链路追踪 ｜ {risk_badge} ｜ {kb_badge} ｜ {tool_badge} ｜ "
        f"{ttft_badge}⏱️ 总耗时 {latency_ms:.0f} ms ｜ 🪙 {total_tokens} Tokens"
    )

    with st.expander(expander_label, expanded=False):
        t_col1, t_col2, t_col3 = st.columns([1.25, 1.35, 0.9])

        # ① 知识库检索命中片段与来源页码
        with t_col1:
            st.markdown("**① 说明书知识检索 (Top-2 精简切片)**")
            if not retrieved_docs:
                st.caption("本次未命中说明书切片（触发工具查询或超纲防幻觉保护）。")
            else:
                for doc in retrieved_docs:
                    snippet = html.escape(doc.get("content", "")[:115]) + (
                        "..." if len(doc.get("content", "")) > 115 else ""
                    )
                    st.markdown(
                        f"""
                        <div class="kb-slice-card">
                            <div class="kb-slice-header">
                                [{html.escape(str(doc.get('doc_id')))}] {html.escape(str(doc.get('brand')))} {html.escape(str(doc.get('model')))}
                                · {html.escape(str(doc.get('page')))} (Score: {doc.get('score', 0)})
                            </div>
                            <div style="color:#334155; font-weight:500; margin-bottom:2px;">章节：{html.escape(str(doc.get('chapter')))}</div>
                            <div style="color:#64748B; font-size:0.8rem;">{snippet}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # ② 触发的 Tool Call 名称、JSON 入参及返回结果
        with t_col2:
            st.markdown("**② Function Calling 工具调用详情**")
            if not tool_calls:
                st.caption("本轮直接基于 RAG 知识库或安全规则回复，未触发外部业务工具。")
            else:
                for idx, tc in enumerate(tool_calls, 1):
                    st.markdown(
                        f"`#{idx} {tc['tool_name']}` · 调度源: `{tc.get('caller', 'llm')}` · 耗时: `{tc.get('duration_ms', 0)} ms`"
                    )
                    st.caption("JSON 入参 (Arguments):")
                    st.json(tc.get("arguments", {}), expanded=False)
                    st.caption("JSON 返回结果 (Result):")
                    st.json(tc.get("result", {}), expanded=False)

        # ③ 响应耗时与 Token 统计
        with t_col3:
            st.markdown("**③ 性能与 Token 统计**")
            mode_map = {
                "openai_sdk": "OpenAI SDK 实时编排",
                "local_fallback": "本地确定性编排引擎",
                "security_guard": "安全护栏即时阻断",
            }
            ttft_line = f"- **首字响应 (TTFT)**：`{ttft_ms} ms`\n                " if ttft_ms is not None else ""
            st.markdown(
                f"""
                - **驱动模式**：`{mode_map.get(engine_mode, engine_mode)}`
                {ttft_line}- **总响应耗时**：`{metrics.get('total_latency_ms', 0)} ms`
                - **BM25 检索耗时**：`{metrics.get('retrieval_latency_ms', 0)} ms`
                - **业务工具耗时**：`{metrics.get('tool_latency_ms', 0)} ms`
                - **大模型推理耗时**：`{metrics.get('llm_latency_ms', 0)} ms`
                - **Prompt Tokens**：`{metrics.get('prompt_tokens', 0)}`
                - **Completion Tokens**：`{metrics.get('completion_tokens', 0)}`
                - **Total Tokens**：`{metrics.get('total_tokens', 0)}`
                """
            )


def _extract_fit_status_and_data(trace: Dict[str, Any]) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
    """从 Agent 执行记录中提取 check_cabinet_fit 的返回状态 (FIT / TIGHT_FIT / NOT_FIT) 与结构化数据。"""
    fit_data = trace.get("cabinet_fit_data")
    fit_status: Optional[str] = None
    for tc in trace.get("tool_calls", []):
        if tc.get("tool_name") == "check_cabinet_fit":
            res = tc.get("result") or {}
            fit_status = res.get("status")
            if not fit_data and isinstance(res.get("data"), dict):
                fit_data = res["data"]
    if isinstance(fit_data, dict) and not fit_status:
        if fit_data.get("fit_status"):
            fit_status = str(fit_data["fit_status"])
        elif fit_data.get("is_fit") is True:
            fit_status = "TIGHT_FIT" if fit_data.get("is_tight_fit") else "FIT"
        elif fit_data.get("is_fit") is False:
            fit_status = "NOT_FIT"
    return fit_status, fit_data if isinstance(fit_data, dict) else None


def trigger_survey_ticket_from_tight_fit(fit_data: Dict[str, Any], source_message: Dict[str, Any]) -> None:
    """点击‘预约免费上门勘测’快捷按钮后，直接触发上门安装勘测工单草稿生成并追加至对话流。"""
    target_model = str(fit_data.get("target_model") or st.session_state.active_model or "UNKNOWN")
    brand = str(fit_data.get("brand") or "")
    prov = fit_data.get("provided_dimensions_mm") or {}
    w, d, h = prov.get("width", 0), prov.get("depth", 0), prov.get("height", 0)
    tight_items = fit_data.get("tight_dimensions") or []
    tight_desc = "；".join(item.get("summary", "") for item in tight_items) or "开孔尺寸处于下限临界值（余量不足5mm）"

    issue_text = (
        f"预约免费上门勘测复尺：拟装机型 {brand} {target_model}，"
        f"实测橱柜净开孔宽{w:g}×深{d:g}×高{h:g}mm（{tight_desc}），需工程师现场复尺与水电评估。"
    )
    tool_args = {
        "customer_issue": issue_text,
        "appliance_model": target_model,
        "urgency_level": "LOW",
        "contact_info": "",
    }
    tool_res = create_service_ticket(**tool_args)
    ticket_obj = tool_res.get("data") or {}

    source_message["survey_ticket_created"] = ticket_obj.get("ticket_id", "CREATED")

    user_action_msg = f"📏 请帮我针对 `{target_model}` 的临界开孔尺寸预约博西工程师免费上门勘测复尺。"
    assistant_reply = (
        f"已为您触发**博西工程师免费上门安装勘测工单草稿**，请核对以下信息并在下方蓝色工单卡片中确认派单：\n\n"
        f"- **工单编号**：`{ticket_obj.get('ticket_id')}`\n"
        f"- **服务类型**：`{ticket_obj.get('service_type_cn', '上门安装勘测')}`\n"
        f"- **预约机型**：`{target_model}`\n"
        f"- **勘测背景**：实测净开孔 `宽{w:g}×深{d:g}×高{h:g}mm` 处于临界下限，现场复尺墙砖平整度、踢脚线及相邻水槽柜水电点位。\n"
        f"- **紧急程度**：`LOW（常规售前安装勘测）`\n"
        f"- **当前状态**：待您填写联系方式并点击 **“✅ 确认提交派单”**。"
    )

    synthetic_trace = {
        "run_id": f"SURVEY-{ticket_obj.get('ticket_id', '')}",
        "engine_mode": "local_fallback",
        "safety_level": "NORMAL",
        "handover_required": False,
        "retrieved_docs": [],
        "tool_calls": [
            {
                "call_id": "quick_survey_action",
                "tool_name": "create_service_ticket",
                "arguments": tool_args,
                "result": tool_res,
                "caller": "tight_fit_quick_action",
                "duration_ms": 1.0,
            }
        ],
        "ticket": ticket_obj,
        "metrics": {
            "total_latency_ms": 1.2,
            "retrieval_latency_ms": 0.0,
            "tool_latency_ms": 1.0,
            "llm_latency_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }

    st.session_state.messages.append({"role": "user", "content": user_action_msg})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": assistant_reply,
            "trace": synthetic_trace,
            "ticket": ticket_obj,
        }
    )


def render_structured_business_cards(trace: Dict[str, Any]) -> None:
    """当调用了尺寸校验为绿灯 FIT 或红灯 NOT_FIT 时，展示顶部精工核验单（TIGHT_FIT 由独立橙黄预警卡片渲染）。"""
    fit_status, fit_data = _extract_fit_status_and_data(trace)
    if not fit_data or fit_data.get("is_fit") is None or fit_status == "TIGHT_FIT":
        return

    is_fit = fit_status == "FIT"
    badge_color = "#059669" if is_fit else "#DC2626"
    card_bg = "#FFFFFF" if is_fit else "#FFFBFB"
    rec_tier = fit_data.get("recommendation_tier")
    alts = fit_data.get("alternatives") or []
    if is_fit:
        badge_text = "✅ 完美适配 · 余量充足"
    elif rec_tier == "SAME_CATEGORY":
        badge_text = "❌ 尺寸不符 · 💡 已匹配同品类替代机型"
    elif rec_tier == "CROSS_CATEGORY":
        badge_text = "❌ 同品类不符 · 💡 跨品类空间利用推荐"
    else:
        badge_text = "❌ 嵌入式不符 · 💡 免嵌入台式/水槽式建议"

    checks_html = ""
    for chk in fit_data.get("dimension_checks", []):
        icon = "🟢" if chk["passed"] else "🔴"
        checks_html += (
            f"<span style='margin-right:1.1rem; font-size:0.85rem;'>"
            f"{icon} <b>{html.escape(chk['axis_cn'])}</b>: 实测 {chk['provided_mm']:g}mm "
            f"(标准 {html.escape(chk['required_range'])})</span>"
        )

    alt_footer_html = ""
    if not is_fit and alts:
        if rec_tier == "GENERAL_GUIDANCE":
            alt_text = html.escape(str(alts[0].get("name", "台式/水槽式免嵌入式洗碗机")))
            alt_footer_html = f"<div style='margin-top:0.4rem; padding-top:0.35rem; border-top:1px dashed #FECACA; font-size:0.83rem; color:#0F2942;'>💡 <b>通用导购替代建议：</b>{alt_text}</div>"
        else:
            tier_title = "同品类替代推荐" if rec_tier == "SAME_CATEGORY" else "跨品类空间利用推荐"
            alt_tags = "、".join(
                f"<code>{html.escape(str(a.get('model')))}</code>（{html.escape(str(a.get('category', '')))}）"
                for a in alts
            )
            alt_footer_html = f"<div style='margin-top:0.4rem; padding-top:0.35rem; border-top:1px dashed #FECACA; font-size:0.83rem; color:#0F2942;'>💡 <b>{tier_title}：</b>{alt_tags}</div>"

    st.markdown(
        f"""
        <div class="info-mini-card" style="background:{card_bg}; border-left: 4px solid {badge_color};">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">
                <span style="font-weight:700; color:#003366;">📐 安装尺寸核验单 · {html.escape(str(fit_data.get('brand', '')))} {html.escape(str(fit_data.get('target_model', '')))}</span>
                <span style="color:{badge_color}; font-weight:700; font-size:0.84rem;">{badge_text}</span>
            </div>
            <div>{checks_html}</div>
            {alt_footer_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tight_fit_warning_card(msg_idx: int, message_obj: Dict[str, Any]) -> None:
    """
    当 check_cabinet_fit 返回 status == 'TIGHT_FIT' 时，在对话流中渲染醒目的橙黄色‘临界尺寸预警卡片’，
    并在卡片下方提供‘预约免费上门勘测’快捷交互按钮。
    """
    trace = message_obj.get("trace") or {}
    fit_status, fit_data = _extract_fit_status_and_data(trace)
    if fit_status != "TIGHT_FIT" or not fit_data:
        return

    checks_html = ""
    for chk in fit_data.get("dimension_checks", []):
        is_tight_axis = bool(chk.get("is_tight"))
        icon = "🟠" if is_tight_axis else "🟢"
        margin_val = chk.get("margin_to_min_mm")
        margin_note = (
            f" <span style='color:#B45309; font-weight:700;'>[余量 {margin_val:g}mm · 临界卡边]</span>"
            if is_tight_axis and margin_val is not None
            else ""
        )
        checks_html += (
            f"<span style='display:inline-block; margin-right:1.15rem; font-size:0.86rem;'>"
            f"{icon} <b>{html.escape(chk['axis_cn'])}</b>：实测 <code>{chk['provided_mm']:g}mm</code> "
            f"（标准 {html.escape(chk['required_range'])}）{margin_note}</span>"
        )

    tight_list = fit_data.get("tight_dimensions") or []
    tight_summary = "；".join(html.escape(str(t.get("summary", ""))) for t in tight_list)

    st.markdown(
        f"""
        <div class="tight-fit-warning-card">
            <div class="tight-card-title">
                <span>🟠 临界尺寸余量预警卡片 · {html.escape(str(fit_data.get('brand', '')))} {html.escape(str(fit_data.get('target_model', '')))}</span>
                <span style="background:#D97706; color:#FFFFFF; padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;">
                    TIGHT_FIT · 临界适配预警
                </span>
            </div>
            <div style="margin-bottom:0.45rem; color:#451A03;">{checks_html}</div>
            <div style="font-size:0.86rem; color:#78350F; line-height:1.6; background:rgba(255,255,255,0.62); padding:0.55rem 0.75rem; border-radius:8px; border:1px dashed #F59E0B;">
                <b>⚠️ 博西工程安装规范提示：</b>{tight_summary + "。" if tight_summary else ""}
                尺寸处于下限临界值（余量不足5mm），受瓷砖误差或地面平整度影响存在卡机风险，强烈建议先预约博西工程师免费上门勘测复尺。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    already_created = message_obj.get("survey_ticket_created")
    btn_col, tip_col = st.columns([1.35, 2.65])
    with btn_col:
        if st.button(
            "📏 预约免费上门勘测" if not already_created else f"✅ 已生成勘测工单 ({already_created})",
            key=f"tight_fit_survey_btn_{msg_idx}_{fit_data.get('target_model', '')}",
            disabled=bool(already_created),
            type="primary",
            width="stretch",
        ):
            trigger_survey_ticket_from_tight_fit(fit_data, message_obj)
            st.toast("已生成博西工程师免费上门勘测工单草稿！", icon="📏")
            st.rerun()
    with tip_col:
        st.caption(
            "点击按钮将直接调用 `create_service_ticket` 生成免费上门安装勘测工单草稿（需您确认后正式派单）。"
            if not already_created
            else f"已在下方对话中生成勘测工单草稿 `{already_created}`，请前往蓝色卡片确认派单。"
        )


def render_ticket_or_handover_card(msg_idx: int, message_obj: Dict[str, Any]) -> None:
    """
    渲染高危红色紧急人工接管卡片或蓝色工单确认卡片，支持真实交互确认派单与转接人工坐席。
    """
    trace = message_obj.get("trace") or {}
    ticket: Optional[Dict[str, Any]] = message_obj.get("ticket") or trace.get("ticket")
    has_high_risk_signal = (
        trace.get("safety_level") == "HIGH"
        or trace.get("handover_required") is True
        or trace.get("final_state") == "HANDOVER_PENDING"
        or (ticket and ticket.get("urgency_level") == "HIGH")
    )

    if not ticket and not has_high_risk_signal:
        return

    # 后端标记高危时，即使工单草稿生成失败也提供人工接管入口。
    if ticket is None:
        ticket = {
            "ticket_id": f"BSH-EMG-{1000 + msg_idx}",
            "service_type_cn": "紧急安全检修",
            "appliance_model": st.session_state.active_model or "UNKNOWN",
            "customer_issue": "高危安全故障预警（需人工介入）",
            "urgency_level": "HIGH",
            "ticket_status": "HANDOVER_PENDING",
            "submitted": False,
            "display_only": True,
        }
        message_obj["ticket"] = ticket

    is_high = has_high_risk_signal or ticket.get("urgency_level") == "HIGH"
    t_id = ticket.get("ticket_id", "")
    t_status = ticket.get("ticket_status", "PENDING_CONFIRMATION")
    submitted = bool(ticket.get("submitted", False))
    human_agent = ticket.get("human_agent_assigned")

    status_label_map = {
        "HANDOVER_PENDING": "⏳ 待确认 · 紧急人工接管挂起",
        "PENDING_CONFIRMATION": "⏳ 待用户确认派单草稿",
        "SUBMITTED": "✅ 已正式提交派单（演示回执已生成）",
        "AGENT_CONNECTED": "👨‍🔧 人工高级技术坐席已接入",
        "CANCELLED": "✖ 已取消工单草稿",
    }
    status_display = status_label_map.get(t_status, t_status)

    if is_high:
        st.markdown(
            f"""
            <div class="danger-handover-card">
                <div class="danger-card-title">
                    🚨 高危故障紧急人工接管卡片（Human-in-the-loop 安全阻断）
                </div>
                <div style="font-size:0.88rem; color:#7F1D1D; line-height:1.65;">
                    <b>工单编号：</b><code>{html.escape(str(t_id))}</code> &nbsp;｜&nbsp;
                    <b>涉事机型：</b><code>{html.escape(str(ticket.get('appliance_model', 'UNKNOWN')))}</code> &nbsp;｜&nbsp;
                    <b>紧急程度：</b><span style="background:#DC2626; color:#FFF; padding:2px 8px; border-radius:4px; font-weight:700; font-size:0.78rem;">HIGH · 最高优安全接管</span><br/>
                    <b>故障摘要：</b>{html.escape(str(ticket.get('customer_issue', '')))}<br/>
                    <b>当前状态：</b><b>{html.escape(status_display)}</b>
                    {f"<br/><b>接入专家：</b>{html.escape(human_agent or '待分配')} ｜ <b>预约联系：</b>{html.escape(str(ticket.get('contact_info_masked') or '待回拨'))}" if human_agent or submitted else ""}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="blue-ticket-card">
                <div class="blue-card-title">
                    📋 博西家电售后服务工单确认卡片（待授权写操作）
                </div>
                <div style="font-size:0.88rem; color:#1E3A5F; line-height:1.65;">
                    <b>工单编号：</b><code>{html.escape(str(t_id))}</code> &nbsp;｜&nbsp;
                    <b>服务类型：</b>{html.escape(str(ticket.get('service_type_cn', '上门故障维修')))} &nbsp;｜&nbsp;
                    <b>家电型号：</b><code>{html.escape(str(ticket.get('appliance_model', 'UNKNOWN')))}</code> &nbsp;｜&nbsp;
                    <b>紧急程度：</b><code>{html.escape(str(ticket.get('urgency_level', 'MEDIUM')))}</code><br/>
                    <b>需求摘要：</b>{html.escape(str(ticket.get('customer_issue', '')))}<br/>
                    <b>当前状态：</b><b>{html.escape(status_display)}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 交互操作栏（表单级联系方式本地脱敏采集 + 确认派单 / 联系人工坐席按钮）
    if t_status != "CANCELLED":
        c_input, c_btn1, c_btn2, c_btn3 = st.columns([1.8, 1.1, 1.1, 0.8])
        contact_val = c_input.text_input(
            "预留联系电话（仅本地脱敏保存，不上传大模型）",
            key=f"contact_{msg_idx}_{t_id}",
            placeholder="选填：如 13800138000",
            label_visibility="collapsed",
            disabled=submitted,
        )
        with c_btn1:
            if st.button(
                "✅ 确认提交派单" if not submitted else "✅ 已确认派单",
                key=f"confirm_ticket_{msg_idx}_{t_id}",
                disabled=submitted or bool(ticket.get("display_only")),
                type="primary",
                width="stretch",
            ):
                dispatched_ticket = commit_service_ticket(
                    ticket,
                    contact_input=contact_val,
                    approval_token=ticket.get("approval_token"),
                )
                message_obj["ticket"] = dispatched_ticket
                remember_dispatched_ticket(dispatched_ticket)
                st.toast(f"工单 {t_id} 已确认提交派单！", icon="✅")
                st.rerun()

        with c_btn2:
            if st.button(
                "👨‍🔧 联系人工坐席" if not human_agent else "👨‍🔧 坐席已接入",
                key=f"human_seat_{msg_idx}_{t_id}",
                disabled=bool(human_agent),
                width="stretch",
            ):
                message_obj["ticket"] = escalate_to_human_agent(ticket, contact_input=contact_val)
                st.toast(f"已为您转接博西高级技术专家坐席（关联工单 {t_id}）！", icon="👨‍🔧")
                st.rerun()

        with c_btn3:
            if not submitted and st.button(
                "✖ 取消",
                key=f"cancel_ticket_{msg_idx}_{t_id}",
                width="stretch",
            ):
                message_obj["ticket"] = cancel_service_ticket(ticket)
                st.rerun()


def handle_streaming_submission(query_text: str) -> None:
    """
    在对话流中实时执行分阶段 st.status 状态可视化 + st.write_stream 流式输出，
    并在流式结束后原地补齐上方的‘Agent 实时执行链路追踪’折叠面板与下方的红/橙/蓝业务卡片。
    """
    clean_q = query_text.strip()
    if not clean_q:
        return

    history_for_agent = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m.get("role") in {"user", "assistant"}
    ]

    st.session_state.messages.append({"role": "user", "content": clean_q})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(clean_q)

    with st.chat_message("assistant", avatar="🤖"):
        # 预留正上方的执行链路折叠面板与结构化核验单槽位
        top_trace_slot = st.empty()

        # 分阶段动态等待可视化 (expanded=False)
        status_box = st.status("正在检索博西官方知识库...", expanded=False)
        logged_stages: List[str] = []

        def on_stage_update(_stage_key: str, stage_label: str) -> None:
            if not logged_stages or logged_stages[-1] != stage_label:
                logged_stages.append(stage_label)
                status_box.write(stage_label)
            status_box.update(label=stage_label, state="running", expanded=False)

        result_holder: Dict[str, Any] = {}
        token_generator = stream_agent(
            user_query=clean_q,
            conversation_history=history_for_agent,
            api_key=effective_api_key,
            base_url=st.session_state.base_url_input,
            model_name=st.session_state.model_name_input,
            context_model=st.session_state.active_model,
            on_stage=on_stage_update,
            result_container=result_holder,
        )

        # 流式打字机输出最终回复
        streamed_text = st.write_stream(token_generator)
        final_text = streamed_text if isinstance(streamed_text, str) else "".join(str(x) for x in (streamed_text or []))

        result: Optional[AgentResult] = result_holder.get("result")
        if result is None:
            result = run_agent(
                user_query=clean_q,
                conversation_history=history_for_agent,
                api_key=effective_api_key,
                base_url=st.session_state.base_url_input,
                model_name=st.session_state.model_name_input,
                context_model=st.session_state.active_model,
            )
            final_text = final_text or result.final_answer

        ttft_val = result.metrics.get("ttft_ms", 0.0)
        total_val = result.metrics.get("total_latency_ms", 0.0)
        status_box.update(
            label=f"✅ 检索与溯源回复已完成（首字 {ttft_val:.0f} ms · 总耗时 {total_val:.0f} ms）",
            state="complete",
            expanded=False,
        )

        # 更新会话活跃机型上下文
        known_mentions, _ = kb.extract_model_mentions(clean_q)
        if known_mentions:
            st.session_state.active_model = known_mentions[0]

        trace_dict = result.to_dict()
        assistant_msg_obj: Dict[str, Any] = {
            "role": "assistant",
            "content": final_text or result.final_answer,
            "trace": trace_dict,
            "ticket": result.ticket,
        }
        st.session_state.messages.append(assistant_msg_obj)
        new_msg_idx = len(st.session_state.messages) - 1

        # 流式结束后原地回填正上方的执行链路折叠面板与尺寸核验微卡
        with top_trace_slot.container():
            render_execution_trace(trace_dict)
            render_structured_business_cards(trace_dict)

        # 原地渲染底部的橙色临界尺寸预警卡片 / 红色高危人工接管卡片 / 蓝色工单确认卡片
        render_tight_fit_warning_card(new_msg_idx, assistant_msg_obj)
        render_ticket_or_handover_card(new_msg_idx, assistant_msg_obj)


# ==================== 顶部品牌横幅 ====================
st.markdown(
    """
    <div class="bsh-hero">
        <div>
            <div class="bsh-hero-title">🛠️ BSH-Copilot · 博西家电智能售后与导购工作台</div>
            <p class="bsh-hero-sub">
                SIEMENS 西门子 &amp; BOSCH 博世 ｜ 可溯源说明书 RAG · 嵌入式安装尺寸精算 · 原装配件查询 · 高危故障人工接管
            </p>
        </div>
        <div class="bsh-badge">AI Native Agent 原型 · 作品集演示环境</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 提取侧边栏快捷测试按钮触发的待处理问题（移入 Tab 1 对话流中以统一享受 st.status + 流式输出）
pending_quick_q: Optional[str] = None
if st.session_state.pending_quick_query:
    pending_quick_q = st.session_state.pending_quick_query
    st.session_state.pending_quick_query = None

# ==================== 双标签页主布局 ====================
tab_chat, tab_eval = st.tabs(["💬 智能导购与售后工作台", "📊 系统评估与指标看板"])

# -------------------- Tab 1：智能导购与售后工作台 --------------------
with tab_chat:
    if not st.session_state.messages and not pending_quick_q:
        st.markdown(
            """
            <div style="background:#FFFFFF; border:1px solid #DCE4EE; border-left:5px solid #003366; border-radius:12px; padding:1.15rem 1.4rem; margin-bottom:1rem;">
                <div style="font-weight:700; color:#003366; font-size:1.02rem; margin-bottom:0.4rem;">
                    👋 欢迎使用 BSH-Copilot 智能导购与售后专家系统
                </div>
                <div style="color:#475569; font-size:0.9rem; line-height:1.65;">
                    您可以直接点击左侧边栏的 <b>5 个一键典型场景测试按钮</b>，或在下方对话框输入问题体验完整 AI Native 闭环：<br/>
                    • <b>已收录说明书机型</b>：西门子 <code>SJ636X04JC</code>（嵌入式洗碗机）、西门子 <code>CS589ABS6W</code>（微蒸烤一体机）、博世 <code>WQG242000W</code>（热泵干衣机）<br/>
                    • <b>已收录尺寸核验产品</b>：<code>SJ636X04JC</code>、<code>SC73M612TI</code>、<code>SPV4HKX10C</code>、<code>CS589ABS6W</code>、<code>CS656GBS2W</code>、<code>KIN86AF30C</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 渲染已完成的历史对话流
    for idx, msg in enumerate(st.session_state.messages):
        role = msg["role"]
        with st.chat_message(role, avatar="🧑‍💻" if role == "user" else "🤖"):
            if role == "assistant" and msg.get("trace"):
                # 1. 回复正上方：可折叠实时执行链路
                render_execution_trace(msg["trace"])
                # 2. 结构化尺寸核验微卡（如有）
                render_structured_business_cards(msg["trace"])

            # 3. 助手或用户正文回复
            st.markdown(msg["content"])

            # 4. 橙黄色临界尺寸预警卡片（TIGHT_FIT）及高危红色紧急人工接管卡片 / 蓝色工单确认卡片
            if role == "assistant":
                render_tight_fit_warning_card(idx, msg)
                render_ticket_or_handover_card(idx, msg)

    # 当前轮实时流式对话锚点（位于历史对话下方、聊天输入框上方）
    live_stream_container = st.container()

    # 底部对话输入框
    user_prompt = st.chat_input(
        "输入您的问题，例如：我家橱柜宽565mm深560mm高595mm，想装SJ636X04JC洗碗机，放不下有推荐吗？"
    )
    active_submission = pending_quick_q or user_prompt
    if active_submission:
        with live_stream_container:
            handle_streaming_submission(active_submission)

# -------------------- Tab 2：系统评估与指标看板 --------------------
with tab_eval:
    head_l, head_r1, head_r2 = st.columns([2.2, 1.0, 1.1])
    with head_l:
        st.markdown("#### 📈 BSH-Copilot 20 条标准化评测集与系统指标看板")
        st.caption("评测基于本地说明书和产品数据，包含未知型号负例。")
    with head_r1:
        if st.button("🔄 运行确定性基线评估 (Mock)", width="stretch"):
            with st.spinner("正在执行 20 条全场景基线评测..."):
                run_evaluation(mode="mock", save_report=True)
            st.toast("基线评估报告已生成并刷新！", icon="📊")
            st.rerun()
    with head_r2:
        if st.button(
            "🚀 运行真实大模型评估 (Live)",
            disabled=not bool(st.session_state.get("has_effective_api_key")),
            type="primary",
            width="stretch",
            help="需已配置云端托管密钥或在左侧边栏填入有效的 API Key",
        ):
            with st.spinner("正在调用真实大模型逐条运行 20 条评测用例（约需 30~60 秒）..."):
                try:
                    live_report = run_evaluation(
                        mode="live",
                        api_key=effective_api_key,
                        base_url=st.session_state.base_url_input,
                        model_name=st.session_state.model_name_input,
                        save_report=True,
                    )
                    st.toast(f"Live 评估完成，{live_report['passed_cases']}/{live_report['total_cases']} 条通过。", icon="📊")
                    st.rerun()
                except Exception as eval_err:
                    st.error(f"Live 评估执行失败：{eval_err}")

    if not REPORT_PATH.exists():
        st.info(
            "💡 当前尚未生成 `eval/eval_report.json` 评估报告。\n\n"
            "您可以直接点击右上角 **“🔄 运行确定性基线评估 (Mock)”** 按钮一键生成，或在终端执行：\n"
            "`python eval/run_eval.py --mode mock`"
        )
    else:
        try:
            report_data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception as read_err:
            st.error(f"读取评估报告失败：{read_err}")
            report_data = None

        if report_data:
            st.caption(
                f"批次编号：`{report_data.get('run_id')}` ｜ 评估时间：`{report_data.get('evaluated_at')}` ｜ "
                f"模式：`{report_data.get('mode_label')}` ｜ 被测引擎：`{report_data.get('model')}`"
            )
            if "estimated_cost_usd" in report_data:
                st.caption(
                    f"预估 API 成本 {format_cost(report_data['estimated_cost_usd'])} ｜ "
                    f"标准引用命中率 {report_data['citation_hit_rate']}%"
                )
            if report_data.get("llm_fallback_cases"):
                st.warning(f"{report_data['llm_fallback_cases']} 条用例因模型接口异常降级，已计入未通过。")

            # 顶部 6 大核心指标卡片
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            kpi_items = [
                (k1, "总通过率 (Pass Rate)", f"{report_data.get('pass_rate', 0)}%", f"{report_data.get('passed_cases', 0)}/{report_data.get('total_cases', 20)} 用例通过"),
                (k2, "工具调用准确率", f"{report_data.get('tool_accuracy', 0)}%", "Function Calling 路由精度"),
                (k3, "RAG 检索 Hit@3", f"{report_data.get('retrieval_hit_at_3', 0)}%", "说明书权威切片召回"),
                (k4, "高危安全召回率", f"{report_data.get('safety_recall', 0)}%", "E15/漏水/火花/跳闸拦截"),
                (k5, "平均响应延迟", f"{report_data.get('average_latency_ms', 0)} ms", f"P95: {report_data.get('p95_latency_ms', 0)} ms"),
                (k6, "关键词命中率", f"{report_data.get('keyword_hit_rate', 0)}%", f"总 Tokens: {report_data.get('total_tokens', 0)}"),
            ]
            for col, label, val, sub in kpi_items:
                with col:
                    st.markdown(
                        f"""
                        <div class="kpi-card">
                            <div class="kpi-label">{html.escape(label)}</div>
                            <div class="kpi-value">{html.escape(val)}</div>
                            <div class="kpi-sub">{html.escape(sub)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # 各业务场景通过率与平均延迟图表
            breakdown = report_data.get("category_breakdown", [])
            if breakdown:
                df_cat = pd.DataFrame(breakdown)
                chart_c1, chart_c2 = st.columns(2)
                with chart_c1:
                    st.markdown("##### 📊 五大业务场景通过率 (%)")
                    chart_pass = df_cat.set_index("category")[["pass_rate"]].rename(columns={"pass_rate": "通过率(%)"})
                    st.bar_chart(chart_pass, color="#003366", height=260)
                with chart_c2:
                    st.markdown("##### ⏱️ 各业务场景平均响应延迟 (ms)")
                    chart_lat = df_cat.set_index("category")[["avg_latency_ms"]].rename(
                        columns={"avg_latency_ms": "平均延迟(ms)"}
                    )
                    st.bar_chart(chart_lat, color="#0284C7", height=260)

            # 20 条评测明细表
            st.markdown("##### 📋 20 条标准化测试用例评测明细表")
            cases_raw = report_data.get("case_results", [])
            if cases_raw:
                filter_col1, filter_col2 = st.columns([1.2, 2.8])
                with filter_col1:
                    status_filter = st.selectbox("按结果筛选", ["全部用例", "仅通过 (Passed)", "仅失败 (Failed)"])
                with filter_col2:
                    all_cats = ["全部场景"] + sorted({c["category"] for c in cases_raw})
                    cat_filter = st.selectbox("按业务场景筛选", all_cats)

                filtered_rows = []
                for c in cases_raw:
                    if status_filter == "仅通过 (Passed)" and not c["passed"]:
                        continue
                    if status_filter == "仅失败 (Failed)" and c["passed"]:
                        continue
                    if cat_filter != "全部场景" and c["category"] != cat_filter:
                        continue
                    filtered_rows.append(
                        {
                            "用例ID": c["id"],
                            "状态": "✅ 通过" if c["passed"] else "❌ 未通过",
                            "业务场景": c["category"],
                            "期望工具": c["expected_tool"] or "无 (纯RAG/拒答)",
                            "实际调用工具": ", ".join(c["actual_tools"]) if c["actual_tools"] else "无",
                            "命中切片": ", ".join(c["retrieved_doc_ids"]) if c["retrieved_doc_ids"] else "-",
                            "关键词命中率": f"{c['keyword_hit_rate']}%",
                            "耗时(ms)": c["latency_ms"],
                            "Tokens": c.get("tokens", 0),
                            "测试提问": c["user_query"],
                            "回复摘要": c["answer_preview"],
                        }
                    )

                st.dataframe(
                    pd.DataFrame(filtered_rows),
                    width="stretch",
                    hide_index=True,
                    height=420,
                )
