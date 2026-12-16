import os
import streamlit as st
import pandas as pd
from PIL import Image
from src.agent_workflow import support_agent
from src.mcp_server import ORDERS_DB

st.set_page_config(
    page_title="Smart Support & Churn Agent",
    page_icon="🤖",
    layout="wide"
)

# Sidebar: System Status & Quick Controls
with st.sidebar:
    st.header("⚙️ System Control Panel")
    st.success("● MCP Server: Connected")
    st.success("● ChromaDB RAG: Active")
    st.info("● ML Model: Random Forest")
    st.info("● Vision Model: ResNet18")
    
    st.divider()
    if st.button("🔄 Reset Demo Orders DB", use_container_width=True):
        for oid in ORDERS_DB:
            ORDERS_DB[oid]["refunded"] = False
        st.toast("Orders database reset to default!", icon="✅")

st.title("🤖 Autonomous E-Commerce Support & Churn Retention System")
st.caption("Multi-Agent AI Orchestration • Machine Learning • Computer Vision • RAG • Model Context Protocol (MCP)")

# 3 Professional Tabs
tab1, tab2, tab3 = st.tabs([
    "🎯 Live Support Agent",
    "🗄️ Live MCP Orders Database",
    "🏗️ Architecture & Tech Stack"
])

# ==================== TAB 1: LIVE AGENT ====================
with tab1:
    col1, col2 = st.columns([1, 1.35], gap="large")

    with col1:
        st.subheader("📥 Incoming Customer Ticket")
        
        order_id = st.selectbox("Select Order ID", list(ORDERS_DB.keys()))
        order_info = ORDERS_DB[order_id]
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Product", order_info["item"].split()[0])
        c2.metric("Amount", f"₹{order_info['amount']}")
        c3.metric("Refunded", "Yes" if order_info["refunded"] else "No")
        
        customer_query = st.text_area(
            "Customer Message",
            value="My wireless headphones arrived with a cracked earcup. I want an instant refund.",
            height=95
        )
        
        uploaded_file = st.file_uploader(
            "Upload Product Damage Proof (Image)",
            type=["jpg", "jpeg", "png"]
        )
        
        st.markdown("#### 📊 Customer Telemetry (ML Churn Features)")
        days_inactive = st.slider("Days Since Last Purchase", 0, 120, 65)
        returns = st.slider("Historical Return Count", 0, 10, 4)
        tickets = st.slider("Prior Support Tickets", 0, 15, 5)
        
        run_btn = st.button("🚀 Execute Autonomous Agent", type="primary", use_container_width=True)

    with col2:
        st.subheader("🧠 Multi-Agent Execution & Decision Trace")
        
        if run_btn:
            image_path = ""
            if uploaded_file is not None:
                os.makedirs("temp", exist_ok=True)
                image_path = os.path.join("temp", uploaded_file.name)
                with open(image_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.image(Image.open(image_path), caption="Uploaded Customer Evidence", width=220)

            with st.status("Orchestrating LangGraph Nodes...", expanded=True) as status:
                st.write("🔍 **Node 1 (MCP Tool):** Querying live order database...")
                st.write("📈 **Node 2 (ML Model):** Calculating customer churn probability...")
                st.write("👁️ **Node 3 (DL Vision):** Running ResNet18 defect inspection...")
                st.write("📚 **Node 4 (GenAI RAG):** Searching company return policy vectors...")
                
                result = support_agent.invoke({
                    "order_id": order_id,
                    "customer_query": customer_query,
                    "days_inactive": days_inactive,
                    "returns": returns,
                    "tickets": tickets,
                    "image_path": image_path
                })
                status.update(label="Agent Execution Complete!", state="complete", expanded=False)

            m1, m2 = st.columns(2)
            with m1:
                st.markdown("**1. 📦 MCP Order Lookup**")
                st.code(result["order_details"])
                
                st.markdown("**3. 👁️ Deep Learning Vision (ResNet18)**")
                st.info(result["image_report"])

            with m2:
                st.markdown("**2. 📈 ML Churn Prediction**")
                if "High Risk" in result["churn_risk"]:
                    st.error(result["churn_risk"])
                else:
                    st.success(result["churn_risk"])
                    
                st.markdown("**4. 📚 GenAI Policy Retrieval (RAG)**")
                st.warning(result["policy_info"])

            st.divider()
            st.subheader("✅ Autonomous Resolution & MCP Action")
            if "APPROVED" in result["final_decision"]:
                st.success(result["final_decision"])
            else:
                st.warning(result["final_decision"])
        else:
            st.info("Configure customer ticket parameters on the left and click **Execute Autonomous Agent**.")

# ==================== TAB 2: LIVE MCP DATABASE ====================
with tab2:
    st.subheader("🗄️ Live E-Commerce Order State (Exposed via MCPServer)")
    st.write("This table reflects real-time mutations performed by the AI agent's `process_refund` MCP tool.")
    
    df_orders = pd.DataFrame.from_dict(ORDERS_DB, orient="index").reset_index()
    df_orders.columns = ["Order ID", "Product Name", "Delivery Status", "Amount (INR)", "Refund Processed"]
    st.dataframe(df_orders, use_container_width=True, hide_index=True)

# ==================== TAB 3: ARCHITECTURE ====================
with tab3:
    st.subheader("🏗️ 5-Layer Production AI Architecture")
    st.markdown("""
    | Layer | Technology | Role in Pipeline |
    | :--- | :--- | :--- |
    | **1. Predictive ML** | `Scikit-Learn (Random Forest)` | Evaluates customer inactivity, return frequency, and ticket history to flag high churn-risk users. |
    | **2. Computer Vision** | `PyTorch (ResNet18 CNN)` | Inspects customer-uploaded images to verify physical product damage before refund approval. |
    | **3. GenAI RAG** | `ChromaDB + HuggingFace MiniLM` | Performs semantic search over official company PDF policies to prevent policy hallucinations. |
    | **4. Tool Protocol** | `FastMCP / MCPServer` | Exposes live database read/write operations (`check_order_status`, `process_refund`) safely to the agent. |
    | **5. Agentic Brain** | `LangGraph StateGraph` | Coordinates all 4 modules sequentially and executes autonomous refund decisions. |
    """)