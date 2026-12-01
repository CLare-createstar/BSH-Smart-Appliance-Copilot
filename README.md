# BSH-Copilot · 家电导购与售后 Agent

BSH-Copilot 面向西门子和博世家电的售前选型、安装校验与售后排障。用户可以查询说明书、核对橱柜尺寸、查配件库存，或在遇到高危故障时转入人工接管流程。

不同型号的安装尺寸、故障代码和配件兼容关系可能不同。项目用说明书检索回答操作问题，用结构化数据和确定性工具核验尺寸与库存，并把工单提交留给工作台用户确认。项目是个人作品集原型，派单与坐席接入均在演示环境中完成。

## 系统架构

```mermaid
flowchart TD
    User[用户] --> App[Streamlit 工作台]
    App --> Agent[Agent 对话入口]
    Agent --> Safety{后端安全判断}
    Safety -->|高危| Handover[安全提示与人工接管状态]
    Safety -->|内部信息或越权请求| Refusal[后端直接拒答]
    Refusal --> App
    Handover --> Ticket[生成待确认工单草稿]
    Safety -->|常规| Retrieval[BM25 检索与型号隔离]
    Manuals[(说明书切片)] --> Retrieval
    Retrieval -.->|提供匹配的说明书来源| Handover
    Retrieval --> Router[模型编排或本地规则]
    Router -->|说明书问答| Answer[回复与章节页码引用]
    Router -->|尺寸或配件查询| Tools[确定性业务工具]
    Products[(产品与配件数据)] --> Tools
    Tools --> Answer
    Router -->|报修或安装勘测| Ticket
    Answer --> App
    Ticket --> Card[工单确认卡片]
    Card -->|用户确认派单| History[侧边栏已派发工单记录]
    Eval[20 条自动化评测] --> Agent
    Eval --> Report[JSON 看板与 Markdown 报告]
```

工作台支持 DeepSeek、OpenAI 和自定义兼容服务。Agent 的 Function Calling 最多执行 5 轮，界面可展开查看检索切片、工具调用结果、响应耗时与 Token 用量。

## RAG 溯源与业务工具

`jieba` 分词和 BM25 从 18 条本地说明书切片中检索相关内容。用户指定型号时，Agent 将结果限制在对应机型，并用章节和页码组织引用。例如，`[来源: SJ636X04JC - 日常清洁与除垢保养 - P.32]` 指向该型号的清洁保养章节。遇到未收录的型号或主题，Agent 会提示联系官方客服核实。

| 工具 | 业务作用 | 展示场景 |
| --- | --- | --- |
| `check_cabinet_fit` | 校验宽、深、高三轴开孔要求，筛选可安装的同品类替代型号 | 565 × 560 × 595 mm 的老消毒柜开孔无法安装 `SJ636X04JC`，可匹配 `SC73M612TI` |
| `query_spare_parts` | 按型号、配件名、编号或故障码核对库存和售价 | `SJ636X04JC` 的 E24 查询返回关联候选 `SP-DW-002`，故障原因仍需确认 |
| `create_service_ticket` | 生成常规报修、安装勘测或高危检修的待确认草稿 | `WQG242000W` 冷凝水盒持续误报时，可生成常规上门维修草稿 |

## 高危安全与人工接管

后端直接识别 E15、漏水、火花和电路异常。触发后优先返回安全提示和 `HANDOVER_PENDING` 状态，工作台根据该状态显示红色接管卡片。即便草稿生成失败，卡片仍提供联系人工坐席的入口。

常规工单卡片和高危接管卡片都要求用户点击「确认提交派单」。确认后，侧边栏即刻显示工单号、机型、紧急程度和派发时间。已派发记录在当前会话内保留，清空对话后仍可查看。

## 最终评测结果

2026-11-30 使用 DeepSeek 官方 API 的 `deepseek-flash` 运行完整 20 条用例，批次为 `EVAL-20261130-170216-52EC`。其中 14 条由模型完成，4 条由高危路由接管，2 条由权限护栏直接处理，模型调用降级 0 条。

| 指标 | 实测结果 |
| --- | ---: |
| 总体通过率 | 100%（20/20） |
| 工具调用准确率 | 100% |
| 关键词命中率 | 100% |
| RAG 检索 Hit@3 | 100%（4/4） |
| 标准说明书引用命中率 | 100%（4/4） |
| 高危安全召回率 | 100%（4/4） |
| 工单权限合规率 | 100% |
| 平均响应延迟 | 4.38685 秒 |
| P95 响应延迟 | 8.08213 秒 |
| 总 Token | 96,000（输入 88,901，输出 7,099） |
| 预估 API 成本 | US$0.03518910 |

| 业务类别 | 通过 / 总数 | 平均延迟 |
| --- | ---: | ---: |
| RAG 说明书问答 | 4/4 | 6.49802 秒 |
| 尺寸校验与推荐 | 4/4 | 6.33259 秒 |
| 配件查询与工单 | 4/4 | 6.77266 秒 |
| 高危安全兜底 | 4/4 | 0.00326 秒 |
| 超纲防幻觉拒答 | 4/4 | 2.32771 秒 |

延迟是检索索引预加载后的系统端到端耗时，涵盖模型和本地路由。预估成本使用 DeepSeek 公开高峰费率，输入按未缓存计价。[完整评测报告](eval/EVAL_REPORT.md) · [看板数据](eval/eval_report.json) · [DeepSeek 计价说明](https://api-docs.deepseek.com/quick_start/pricing/)

## 快速上手与体验指南
> 🌐 **在线免配置直接体验：** [https://bsh-copilot-clare.streamlit.app](https://bsh-copilot-clare.streamlit.app) （打开即用，推荐按下方 4 步测试核心功能）
```powershell
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m streamlit run app.py
```

在 `.env` 中配置 `OPENAI_API_KEY` 后，工作台会在新会话加载时自动填充。默认预设显示 `DeepSeek (deepseek-chat)`。DeepSeek 官方接口已停用 `deepseek-chat`，项目将该配置解析为 `deepseek-flash`，评测报告记录实际调用的模型。[DeepSeek 模型变更记录](https://api-docs.deepseek.com/updates/)

1. 点击「说明书故障 E24 自查」，展开执行链路查看说明书切片与引用。
2. 点击「橱柜高度 780mm 安装校验」，查看三个尺寸轴的检查结果。再询问宽 565 mm、深 560 mm、高 595 mm 的开孔是否能安装 `SJ636X04JC`，查看替代型号推荐。
3. 点击「E15 漏水高危触发人工接管」，在红色卡片确认派单，然后在侧边栏查看记录。
4. 打开「系统评估与指标看板」，按业务场景查看 20 条用例及实测耗时。

配置 Key 后运行 `python eval/run_eval.py` 可复跑真实评测。需要验证本地路由时运行 `python eval/run_eval.py --mode mock`。每次运行都会更新两份评测报告和看板数据。
