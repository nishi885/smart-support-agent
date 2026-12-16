# 🤖 Autonomous E-Commerce Support & Churn Retention System

An end-to-end **Multi-Agent AI System** designed to automate e-commerce customer support, verify product defects via Computer Vision, prevent customer churn using Machine Learning, and execute real-time refunds via Model Context Protocol (MCP).

---

## 🏗️ 5-Layer System Architecture

| Layer | Technology | Responsibility |
| :--- | :--- | :--- |
| **1. Predictive ML** | `Scikit-Learn (Random Forest)` | Predicts customer churn probability based on inactivity, past returns, and support ticket history. |
| **2. Computer Vision** | `PyTorch (ResNet18 CNN)` | Inspects customer-uploaded product images to verify physical damage before approving refunds. |
| **3. GenAI RAG** | `ChromaDB + HuggingFace MiniLM` | Retrieves exact company return rules from PDF policy documents via semantic vector search. |
| **4. Tool Protocol** | `FastMCP / MCPServer` | Exposes live order lookup (`check_order_status`) and refund execution (`process_refund`) tools to the agent. |
| **5. Agentic Brain** | `LangGraph (StateGraph)` | Orchestrates all modules sequentially and executes autonomous resolution decisions. |

---

## 🔄 Agent Execution Workflow

```text
Customer Ticket ──▶ [MCP: Order Lookup] ──▶ [ML: Churn Risk] ──▶ [DL: ResNet18 Vision] ──▶ [RAG: Policy Search] ──▶ [Agent Decision & MCP Refund]


#PROJECT STRUCTURE
ai_project/
├── data/
│   └── return_policy.pdf       # Company return & refund policy knowledge base
├── src/
│   ├── ml_churn.py             # Random Forest customer churn prediction model
│   ├── dl_vision.py            # ResNet18 product damage inspection pipeline
│   ├── rag_policy.py           # ChromaDB + HuggingFace RAG policy retriever
│   ├── mcp_server.py           # MCPServer exposing live order & refund tools
│   └── agent_workflow.py       # LangGraph multi-agent state graph orchestrator
├── app.py                      # Multi-tab Streamlit interactive dashboard
└── requirements.txt            # Project dependencies

#CLONE AND SETUP VIRTUAL ENVIRONMENT
git clone <https://github.com/nishi885/smart-support-agent>
cd ai_project
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

#RUN THE INTERACTIVE DASHBOARD


streamlit run app.py