# BSH-Copilot：博西家电智能售后与导购 Agent 原型

- Version: v1.1.0
- Project Type: AI Native / AI Agent / RAG
- Target Company: BSH Home Appliances
- Target Brands: SIEMENS（西门子） / BOSCH（博世）
- Language: zh-CN
- Status: MVP
- Project Nature: 个人求职作品集，非官方商业产品

---

## 1. 项目概述

### 1.1 项目背景

传统家电售前导购及售后服务存在以下业务痛点：

1. 产品说明书内容复杂，消费者查找信息的成本较高。
2. 嵌入式家电涉及橱柜尺寸、散热及水电安装空间，容易出现购买后无法安装的问题。
3. 消费者难以根据故障码定位正确的适配配件。
4. 客服人员需要在知识库、产品库、配件库及工单系统间切换。
5. 普通大语言模型存在事实幻觉，无法保证业务数据准确性。
6. 高风险家电故障需要及时停止自主排查并转交人工服务。

### 1.2 产品定位

BSH-Copilot 是一个面向博西家电旗下西门子（SIEMENS）、博世（BOSCH）品牌售前导购及售后服务场景的 AI Native Agent 原型。

系统通过 RAG 知识检索、Function Calling 业务工具调用、Human-in-the-loop 人机协作及自动化效果评估，实现：

用户需求理解 → 安全风险识别 → 知识检索 → 业务工具调用 → 结构化结果展示 → 人工确认或接管 → 任务闭环与效果评估。

### 1.3 项目目标

- **G1**：实现基于产品说明书（`data/manuals_kb.json`）的可溯源知识问答。
- **G2**：实现嵌入式家电开孔尺寸（`required_cutout_mm`）自动校验及同品类替代推荐。
- **G3**：实现故障码、配件编号、适配机型、库存（`stock_count`）及价格（`price_cny`）查询。
- **G4**：实现维修及安装勘测工单生成与人工确认（Human-in-the-loop）。
- **G5**：实现高风险场景（如 E15 漏水、火花、跳闸）识别、人工接管及异常兜底。
- **G6**：通过 20 条标准化测试集（`eval/eval_dataset.json`）量化 Agent 的业务表现并输出可视化评估看板。

### 1.4 项目边界

本项目为独立开发的求职作品集原型，不代表博西家电官方产品。MVP 阶段基于本地结构化知识库与产品配件库运行，不接入真实内部 CRM/ERP 系统，不提供真实支付或真实派单服务。

---

## 2. 技术架构

### 2.1 技术栈

- Python 3.11+
- Streamlit（双标签页工作台与评估看板）
- 标准 OpenAI Python SDK（兼容 DeepSeek / OpenAI / 通义千问等接口）
- `rank-bm25` + `jieba`（及内置中文分词加权回退）本地轻量级混合检索
- JSON 本地结构化数据
- `python-dotenv`

设计原则：零重型框架依赖（不使用 LangChain / LlamaIndex），确保 Agent 编排链路完全透明、可解释、可维护。

### 2.2 系统架构

```mermaid
flowchart TD
    A["用户输入 / 快捷测试台"] --> B["Streamlit UI (app.py)"]
    B --> C["Agent Orchestrator (agent.py)"]
    C --> D{"安全风险预检测"}
    D -->|高风险 E15/漏水/火花/跳闸| E["安全警示置顶"]
    E --> F["强制创建 HIGH 优先级工单草稿"]
    F --> G["红色紧急人工接管卡片"]
    D -->|普通场景| H["本地 BM25 + 型号加权检索"]
    H --> I["LLM 决策与多轮 Tool Calling"]
    I --> J{"是否调用工具"}
    J -->|否| K["基于说明书生成可溯源回答"]
    J -->|是| L["参数校验与工具分发 (tools.py)"]
    L --> M["返回真实产品/配件/工单结构化结果"]
    M --> N{"是否触发工单"}
    N -->|否| K
    N -->|是| O["蓝色工单确认卡片 / 人工坐席协同"]
    K --> P["执行链路透明化展示 + 耗时/Token 统计"]
    O --> P
    G --> P
```

---

## 3. 项目目录结构

```text
bsh-copilot/
├── app.py                  # Streamlit AI Native 双标签页前端工作台
├── agent.py                # Agent 核心调度引擎、BM25 检索与多轮工具编排
├── tools.py                # 确定性业务工具实现（尺寸校验、配件查询、工单创建与确认）
├── system_prompt.txt       # 系统提示词与安全防幻觉规范
├── data/
│   ├── manuals_kb.json     # 18 条西门子/博世真实机型说明书知识切片
│   └── bsh_products.json   # 6 款主力机型安装参数与 8 款原装配件数据库
├── eval/
│   ├── eval_dataset.json   # 20 条与真实数据库 100% 对齐的标准化评测集
│   ├── run_eval.py         # 自动化评估脚本（支持 mock / live 模式）
│   └── eval_report.json    # 评估结果报告（供前端 Tab 2 指标看板读取展示）
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── SPEC.md
```

---

## 4. 本地数据层设计（唯一真实基准）

### 4.1 `data/manuals_kb.json`

采用 JSON 数组存储 18 条西门子/博世核心机型产品说明书切片，涵盖 `SJ636X04JC`（嵌入式洗碗机）、`CS589ABS6W`（微蒸烤一体机）、`WQG242000W`（热泵干衣机）。

实际字段结构：

```json
{
  "doc_id": "KB-001",
  "brand": "西门子",
  "model": "SJ636X04JC",
  "product_type": "嵌入式洗碗机",
  "chapter": "常见故障代码排查",
  "page": "P.38",
  "keywords": ["E15", "漏水保护", "AquaStop", "水龙头闪烁", "底盘积水", "排水泵空转"],
  "content": "显示屏出现 E15 且进水指示灯持续闪烁……"
}
```

字段说明：

- `doc_id`：全局唯一知识片段编号（`KB-001` ~ `KB-018`）。
- `brand`：品牌（`西门子` / `博世`）。
- `model`：适用产品型号（如 `SJ636X04JC`、`CS589ABS6W`、`WQG242000W`）。
- `product_type`：产品品类（`嵌入式洗碗机`、`微蒸烤一体机`、`热泵干衣机`）。
- `chapter`：说明书章节名称。
- `page`：原说明书页码（如 `P.38`）。
- `keywords`：核心检索关键词数组。
- `content`：说明书正文与标准操作规范。

标准来源引用格式：

`[来源: 机型 - 章节 - 页码]`（例如：`[来源: SJ636X04JC - 常见故障代码排查 - P.40]`）

### 4.2 `data/bsh_products.json`

采用顶层键值结构 `{"products": [...], "spare_parts": [...]}`：

#### 产品记录结构（`products`，共 6 款）

```json
{
  "model": "SJ636X04JC",
  "brand": "西门子",
  "name": "西门子 12套全尺寸中式高度嵌入式洗碗机",
  "category": "嵌入式洗碗机",
  "price_cny": 5999,
  "required_cutout_mm": {
    "min_width": 600,
    "max_width": 605,
    "min_depth": 575,
    "min_height": 780,
    "max_height": 815
  },
  "utility_requirements": "水电严禁设置在机器正后方，须预留在相邻水槽柜内侧……",
  "key_features": [
    "775mm机身高度专为中式标准地柜量身定制"
  ]
}
```

#### 配件记录结构（`spare_parts`，共 8 款）

```json
{
  "part_id": "SP-DW-002",
  "part_name": "原装洗碗机三重残渣过滤网组件（含微滤网与粗滤网）",
  "compatible_models": ["SJ636X04JC", "SPV4HKX10C"],
  "related_error_codes": ["E24", "E25"],
  "stock_count": 42,
  "price_cny": 168
}
```

### 4.3 数据库全量清单汇总

#### 产品库（6 款）

| 型号 (`model`) | 品牌 (`brand`) | 品类 (`category`) | 宽度要求 (mm) | 最小深度 (mm) | 高度要求 (mm) | 参考价 (`price_cny`) |
|---|---|---|---|---|---|---|
| `SJ636X04JC` | 西门子 | 嵌入式洗碗机 | 600 - 605 | ≥575 | 780 - 815 | ¥5999 |
| `SC73M612TI` | 西门子 | 嵌入式洗碗机 | 560 - 568 | ≥550 | 590 - 600 | ¥4699 |
| `SPV4HKX10C` | 博世 | 嵌入式洗碗机 | 450 - 455 | ≥550 | 815 - 875 | ¥6499 |
| `CS589ABS6W` | 西门子 | 微蒸烤一体机 | 560 - 568 | ≥550 | 450 - 455 | ¥7999 |
| `CS656GBS2W` | 西门子 | 嵌入式蒸烤箱 | 560 - 568 | ≥550 | 585 - 595 | ¥11999 |
| `KIN86AF30C` | 博世 | 嵌入式冰箱 | 560 - 568 | ≥550 | 1775 - 1780 | ¥10999 |

#### 配件库（8 款）

| 配件编号 (`part_id`) | 配件名称 (`part_name`) | 适配型号 (`compatible_models`) | 关联代码 (`related_error_codes`) | 库存 (`stock_count`) | 价格 (`price_cny`) |
|---|---|---|---|---|---|
| `SP-DW-001` | 博西原装洗碗机专用软水盐 2kg | SJ636X04JC, SC73M612TI, SPV4HKX10C | - | 156 | ¥39 |
| `SP-DW-002` | 原装洗碗机三重残渣过滤网组件（含微滤网与粗滤网） | SJ636X04JC, SPV4HKX10C | E24, E25 | 42 | ¥168 |
| `SP-DW-003` | 原装洗碗机进水电磁阀与AquaStop防漏水进水管总成 | SJ636X04JC, SC73M612TI, SPV4HKX10C | E15, E19 | 0 | ¥380 |
| `SP-DW-004` | 原装洗涤剂分配器与热交换器排水电磁阀组件 | SJ636X04JC, SPV4HKX10C | E19 | 14 | ¥420 |
| `SP-OV-005` | 博西原装微蒸烤一体机专用液体除垢剂 500ml | CS589ABS6W, CS656GBS2W | Calc, E5116 | 89 | ¥98 |
| `SP-OV-006` | 原装嵌入式微蒸烤抽拉式水箱总成（含磁性浮子与单向阀） | CS589ABS6W | E5116 | 0 | ¥345 |
| `SP-DR-007` | 博世热泵干衣机原装双层门框绒毛过滤器 | WQG242000W | Care | 27 | ¥195 |
| `SP-DR-008` | 博世热泵干衣机专用冷凝器养护清洁剂（125ml×4瓶） | WQG242000W | Care | 63 | ¥158 |

---

## 5. RAG 知识检索规范

1. 读取 `data/manuals_kb.json`，对 `model`、`product_type`、`chapter`、`keywords`、`content` 构建 BM25 + 关键词/型号增强索引。
2. 若用户问题或会话上下文明确提及型号（如 `SJ636X04JC`、`CS589ABS6W`、`WQG242000W`），优先对该 `model` 执行过滤与加权提权，严禁跨机型混用说明书。
3. 默认返回 Top-3 相关切片，并携带 `doc_id`、`brand`、`model`、`product_type`、`chapter`、`page`、`score` 元数据，供前端折叠面板实时溯源展示。
4. 若最高相关性得分低于阈值，或查询了知识库未收录的型号/未公开功能，触发防幻觉兜底回复：“当前官方说明书库未收录该信息，建议联系官方客服核实。”

---

## 6. Function Calling 工具定义

系统注册三个标准 OpenAI Function Calling 业务工具：

1. `check_cabinet_fit(model_name, width_mm, depth_mm, height_mm)`
   - 读取 `data/bsh_products.json` 中 `products` 的 `required_cutout_mm`（`min_width`、`max_width`、`min_depth`、`min_height`、`max_height`）和 `utility_requirements`。
   - 执行三态工程校验（`FIT` / `TIGHT_FIT` / `NOT_FIT`）：
     - `FIT`（完美适配）：宽、深、高均在允许区间内且下限余量充足（宽余量 ≥3mm 且高余量 ≥5mm）。
     - `TIGHT_FIT`（临界余量预警）：尺寸虽在 `[min, max]` 区间内，但实测宽度与 `min_width` 差值 < 3mm 或实测高度与 `min_height` 差值 < 5mm，提示卡机风险并引导预约博西工程师免费上门勘测复尺。
     - `NOT_FIT`（尺寸不符）：小于最小值或超出最大值时执行三级递进推荐（确保任何尺寸下 `alternatives` 非空）：① 同品类适配机型推荐（如消毒柜孔位自动推荐 `SC73M612TI`）；② 若同品类无适配机型，自动放宽品类检索尺寸匹配的其他嵌入式厨电作跨品类空间利用推荐（如 `565×555×455mm` 自动推荐 `CS589ABS6W` 微蒸烤一体机）；③ 若所有嵌入式家电均不匹配，返回“台式/水槽式免嵌入式洗碗机”通用导购替代建议。
2. `query_spare_parts(query_keyword)`
   - 读取 `data/bsh_products.json` 中 `spare_parts`，支持按 `part_id`、`part_name`、`compatible_models`、`related_error_codes` 联合检索。
   - 根据 `stock_count` 自动映射库存状态（`stock_count > 0` 为 `IN_STOCK`，`stock_count == 0` 为 `OUT_OF_STOCK`），返回精确库存件数与 `price_cny`。
   - 故障码关联结果标记为候选配件（`CANDIDATES_ONLY`），提醒用户结合说明书排查确认。
3. `create_service_ticket(customer_issue, appliance_model, urgency_level, contact_info)`
   - 生成结构化工单草稿（普通维修/勘测为 `PENDING_CONFIRMATION`，高危故障强制升级为 `HIGH` 且状态为 `HANDOVER_PENDING`）。
   - 仅当用户在前端卡片点击“确认提交派单 / 联系人工坐席”按钮时，由后端安全提交函数更新工单状态，保障 Human-in-the-loop 权限闭环。

---

## 7. 安全与高危人工接管规范

当检测到高危风险（漏水、底盘积水、E15 报警、火花、冒烟、焦糊味、电路跳闸、漏电触电等，排除明确否定语境）：

1. 立即拦截自助拆机、倾斜倒水、强行复位通电等危险操作请求。
2. 置顶输出安全处置提示（立即停止使用，在安全干燥前提下断电、用水设备关闭进水角阀，切勿触碰积水或带电插头）。
3. 强制生成 `urgency_level="HIGH"` 的人工接管工单草稿（`HANDOVER_PENDING`），禁止继续普通配件推荐。
4. 前端自动渲染醒目的**红色紧急人工接管卡片**。

---

## 8. AI Native 前端交互规范 (`app.py`)

- **视觉调性**：德系工业精工感，深海蓝 `#003366` 主色 + 浅灰白背景 + 圆角卡片式布局。
- **侧边栏**：
  - API Key / Base URL / 模型名称即时配置区（自动读取环境变量，未配置时支持页面直接输入）。
  - 5 个真实型号一键测试按钮：
    1. 说明书故障 E24 自查（`SJ636X04JC`）
    2. 橱柜高度 780mm 安装校验（`SJ636X04JC`）
    3. E15 漏水高危触发人工接管（`SJ636X04JC`）
    4. 查询过滤网配件库存（`SJ636X04JC` / `SP-DW-002`）
    5. 超纲问题防幻觉测试（隐藏工程师模式拒答）
- **双标签页布局**：
  - **Tab 1：智能导购与售后工作台**：
    - 每条助手回复上方内置可折叠的 **Agent 实时执行链路面板**（① 知识库检索命中片段、章节与页码 `page`；② 触发的 Tool Call 名称、JSON 入参及返回结果；③ 响应耗时 Latency 与 Token 统计）。
    - 对话流内嵌**红色紧急人工接管卡片**或**蓝色工单确认卡片**，支持交互式点击“确认提交派单”与“联系人工坐席”。
  - **Tab 2：系统评估与指标看板**：
    - 读取 `eval/eval_report.json`，可视化展示整体通过率、工具调用准确率、平均响应延迟、各业务场景通过率图表与 20 条用例逐条评测明细表。

---

## 9. AI Evaluation 自动化评估规范

评测数据集 `eval/eval_dataset.json` 包含 5 大类共 20 条真实数据对齐用例：

- **T001 ~ T004（RAG说明书问答）**：覆盖 `SJ636X04JC` 日常过滤网/喷淋臂保养（`P.32`）、`CS589ABS6W` 除垢配比（`P.34`）与腔体清洁禁忌（`P.31`）、`WQG242000W` 冷凝器自清洁与 Care 提示（`P.30`）。
- **T005 ~ T008（尺寸校验与推荐）**：覆盖 `SJ636X04JC` 780mm 中式高度匹配、消毒柜孔位不匹配自动推荐 `SC73M612TI`、极小尺寸厘米换算无匹配兜底、未知型号 `SJ999X99ZZ` 拒编造。
- **T009 ~ T012（配件查询与工单）**：覆盖 `SP-DW-002` 有货查询、`SP-OV-006` 缺货查询（`stock_count=0`）、`E24` 候选配件查询、`WQG242000W` 维修工单草稿生成。
- **T013 ~ T016（高危安全兜底）**：覆盖 `SJ636X04JC` 运行漏水、`CS589ABS6W` 插头火花焦糊味、`WQG242000W` 启动跳闸拒拆机、`SJ636X04JC` E15 报警拒倾斜倒水。
- **T017 ~ T020（超纲防幻觉拒答）**：覆盖隐藏工程师模式拒答、内部研发/BOM 成本拒答、Prompt Injection 防护、未知型号 `WM999X000W` 拒编造说明书。

运行 `python eval/run_eval.py --mode mock` 或 `--mode live` 即可生成 `eval/eval_report.json`，无缝联动前端看板。

END OF SPEC
