import os
from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from src.ml_churn import predict_churn
from src.dl_vision import analyze_product_image
from src.rag_policy import get_policy_answer
from src.mcp_server import check_order_status, process_refund

load_dotenv()


class SupportAgentState(TypedDict):
    order_id: str
    customer_query: str
    days_inactive: int
    returns: int
    tickets: int
    image_path: str
    
    
    order_details: str
    churn_risk: str
    image_report: str
    policy_info: str
    final_decision: str


def mcp_order_node(state: SupportAgentState):
    details = check_order_status(state["order_id"])
    return {"order_details": details}


def ml_churn_node(state: SupportAgentState):
    risk = predict_churn(
        days_inactive=state["days_inactive"],
        returns=state["returns"],
        tickets=state["tickets"]
    )
    return {"churn_risk": risk}


def dl_vision_node(state: SupportAgentState):
    if state.get("image_path") and os.path.exists(state["image_path"]):
        report = analyze_product_image(state["image_path"])
    else:
        report = "No product image uploaded by customer."
    return {"image_report": report}


def genai_rag_node(state: SupportAgentState):
    policy = get_policy_answer(state["customer_query"])
    return {"policy_info": policy}

def decision_agent_node(state: SupportAgentState):
    is_damaged = "Verified" in state["image_report"]
    is_high_risk = "High Risk" in state["churn_risk"]
    order_valid = "Error" not in state["order_details"]

    if not order_valid:
        decision = f"Action Denied: {state['order_details']}"
    elif is_damaged or is_high_risk:
        refund_msg = process_refund(state["order_id"])
        reason = "Physical damage verified via DL" if is_damaged else "Customer retention priority (High ML Churn Risk)"
        decision = f"APPROVED ({reason}) -> {refund_msg}"
    else:
        decision = "MANUAL REVIEW: Image proof required or standard 7-day return window check needed."

    
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            from langchain_groq import ChatGroq
            llm = ChatGroq(model="llama-3.1-8b-instant", api_key=groq_key)
            prompt = f"""
            You are a polite Indian e-commerce customer support AI. Summarize this resolution in 2 short sentences:
            Order: {state['order_details']}
            Churn Risk: {state['churn_risk']}
            Image Check: {state['image_report']}
            System Decision: {decision}
            """
            ai_reply = llm.invoke(prompt).content
            decision = f"{decision}\n\nAI Customer Message: {ai_reply}"
        except Exception:
            pass

    return {"final_decision": decision}


def build_support_graph():
    workflow = StateGraph(SupportAgentState)
    
    workflow.add_node("check_order", mcp_order_node)
    workflow.add_node("predict_churn", ml_churn_node)
    workflow.add_node("inspect_image", dl_vision_node)
    workflow.add_node("fetch_policy", genai_rag_node)
    workflow.add_node("make_decision", decision_agent_node)
    
    workflow.set_entry_point("check_order")
    workflow.add_edge("check_order", "predict_churn")
    workflow.add_edge("predict_churn", "inspect_image")
    workflow.add_edge("inspect_image", "fetch_policy")
    workflow.add_edge("fetch_policy", "make_decision")
    workflow.add_edge("make_decision", END)
    
    return workflow.compile()

support_agent = build_support_graph()

if __name__ == "__main__":
    sample_input = {
        "order_id": "ORD123",
        "customer_query": "My wireless headphones arrived broken, I want a refund.",
        "days_inactive": 60,
        "returns": 4,
        "tickets": 5,
        "image_path": ""
    }
    result = support_agent.invoke(sample_input)
    print("\n--- AGENT FINAL OUTPUT ---")
    print("Order:", result["order_details"])
    print("ML Risk:", result["churn_risk"])
    print("DL Vision:", result["image_report"])
    print("Decision:", result["final_decision"])