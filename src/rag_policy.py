import os
from fpdf import FPDF
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

PDF_PATH = "data/return_policy.pdf"

def create_dummy_policy_pdf():
    os.makedirs("data", exist_ok=True)
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    policy_text = """
    COMPANY RETURN & REFUND POLICY (2026)
    
    1. Damaged Products: If a customer receives a physically damaged or broken item, they are eligible for a 100% instant refund or free replacement within 7 days of delivery, provided they upload photo proof.
    2. High-Value Loyal/At-Risk Customers: For customers flagged as High Churn Risk, support agents are authorized to approve instant refunds without waiting for return pickup to retain the customer.
    3. Electronics & Accessories: Headphones, chargers, and smartwatches must be reported within 7 days for manufacturing defects or transit damage.
    4. Non-Refundable Items: Opened software licenses and used personal care items are not eligible for refund unless damaged in transit.
    """
    for line in policy_text.strip().split("\n"):
        pdf.cell(200, 10, txt=line.strip(), ln=True)
    pdf.output(PDF_PATH)
    print("Dummy return_policy.pdf created!")

def get_policy_answer(query: str) -> str:
    if not os.path.exists(PDF_PATH):
        create_dummy_policy_pdf()
        
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    chunks = splitter.split_documents(docs)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings)
    
    results = vectorstore.similarity_search(query, k=2)
    return "\n".join([doc.page_content for doc in results])

if __name__ == "__main__":
    print(get_policy_answer("My headphones arrived broken, can I get a refund?"))