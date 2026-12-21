import pandas as pd
import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

# Paste the Kaggle path to your uploaded CSV file
FILE_PATH = "/kaggle/input/datasets/aaryapatel01/college-faqs/faqs.csv"

df = pd.read_csv(FILE_PATH)

df["Category"] = df["Category"].fillna("General").astype(str).str.strip()
df["Question"] = df["Question"].fillna("").astype(str).str.strip()
df["Keywords"] = df["Keywords"].fillna("").astype(str).str.strip()
df["HasAnswer"] = df["Answer"].notna() & (df["Answer"].astype(str).str.strip() != "")
df["Answer"] = df["Answer"].fillna("").astype(str).str.strip()

# Remove trailing source tags like "(Vellore Institute of Technology)"
df["Answer"] = df["Answer"].str.replace(
    r"\s*\((Vellore Institute of Technology|VIT Admissions|VIT Blogs)\)\s*$",
    "",
    regex=True,
)

# Turn each row into one clean text document (chunk) for RAG
documents = []
for _, row in df.iterrows():
    ans_text = row["Answer"] if row["HasAnswer"] else "Not available in the dataset."
    doc = (
        f"FAQ ID: {row['ID']}\n"
        f"Category: {row['Category']}\n"
        f"Question: {row['Question']}\n"
        f"Answer: {ans_text}\n"
        f"Keywords: {row['Keywords']}"
    )
    documents.append(doc)

print(f"Loaded {len(documents)} FAQ documents!")
print("\nSample document:\n" + documents[0])

# 1. Load a small, fast embedding model (converts text -> vectors)
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Create embeddings for every FAQ row (only Question + Category + Keywords for cleaner search)
search_texts = (
    df["Question"] + " | " + df["Category"] + " | " + df["Keywords"]
).tolist()

embeddings = embed_model.encode(search_texts, convert_to_numpy=True, show_progress_bar=True)
embeddings = np.asarray(embeddings, dtype="float32")

# Normalize so inner product == cosine similarity
faiss.normalize_L2(embeddings)

# 3. Store vectors inside a FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

print(f"FAISS vector DB ready! Stored {index.ntotal} vectors (size {dimension}).")

LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
has_gpu = torch.cuda.is_available()

print(f"Loading LLM on {'GPU' if has_gpu else 'CPU'}... (first time takes ~1 min)")

tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
model = AutoModelForCausalLM.from_pretrained(
    LLM_NAME,
    torch_dtype=torch.float16 if has_gpu else torch.float32,
    device_map="auto" if has_gpu else None,
)
model.eval()

print("LLM loaded successfully!")

# ---- Step R: Retrieve relevant FAQs from FAISS ----
def retrieve(query, top_k=3):
    q_vec = embed_model.encode([query], convert_to_numpy=True)
    q_vec = np.asarray(q_vec, dtype="float32")
    faiss.normalize_L2(q_vec)

    scores, indices = index.search(q_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "id": int(df.iloc[idx]["ID"]),
            "question": df.iloc[idx]["Question"],
            "category": df.iloc[idx]["Category"],
            "score": float(score),
            "document": documents[idx],
        })
    return results


# ---- Steps A + G: Augment prompt & Generate answer with LLM ----
def ask_rag_bot(user_question, top_k=3, min_similarity=0.35, show_sources=True):
    # 1. Retrieve top matching FAQ rows
    hits = retrieve(user_question, top_k=top_k)

    # Reject completely unrelated questions before calling the LLM
    if not hits or hits[0]["score"] < min_similarity:
        return (
            "Sorry, I couldn't find relevant information in the VIT Bhopal FAQ dataset. "
            "Please ask about admissions, academics, FFCS, VTOP, exams, hostel, fees, or placements."
        )

    # 2. Build the context string from retrieved documents
    context = "\n\n---\n\n".join(hit["document"] for hit in hits)

    # 3. Strict system prompt so the LLM does NOT make up facts
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful college FAQ assistant for VIT Bhopal University. "
                "Answer the student's question using ONLY the FAQ context provided below. "
                "Keep your answer clear, friendly, and concise. "
                "If the context says 'Not available in the dataset' or does not contain the answer, "
                "honestly say that the information is not available in the dataset and advise checking "
                "VTOP or contacting the official VIT Bhopal office. Never invent rules, dates, or fees."
            ),
        },
        {
            "role": "user",
            "content": f"FAQ Context:\n{context}\n\nStudent Question: {user_question}",
        },
    ]

    # 4. Format prompt for Qwen and generate answer
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,  # greedy = more factual, less hallucination
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    if show_sources:
        sources = ", ".join(
            f"FAQ #{h['id']} ({h['score']:.2f})" for h in hits
        )
        return f"{answer}\n\n[Sources: {sources}]"
    return answer

# Interactive chat loop
print("VIT Bhopal RAG Chatbot Ready! (type 'exit' to stop)\n")
while True:
    user_q = input("You: ").strip()
    if user_q.lower() in ["exit", "quit", "bye"]:
        print("Bot: Goodbye!")
        break
    if not user_q:
        continue
    print("\nBot:", ask_rag_bot(user_q), "\n")
    
    
import gradio as gr

def chat_fn(message, history):
    text = message.strip()
    if not text:
        return "Please type a question about VIT Bhopal University."
    if text.lower() in {"hi", "hello", "hey", "namaste"}:
        return "Hello! Ask me anything about VIT Bhopal (admissions, FFCS, VTOP, exams, hostel, fees, placements)."
    return ask_rag_bot(text, top_k=3, min_similarity=0.35, show_sources=True)

demo = gr.ChatInterface(
    fn=chat_fn,
    title="VIT Bhopal University — RAG FAQ Chatbot",
    description="Ask questions about admissions, academics, FFCS, VTOP, hostel, fees, exams, and placements.",
    examples=[
        "Where is VIT Bhopal located?",
        "What is FFCS and can I choose my own faculty?",
        "Is JEE Main accepted for admission?",
        "How do I pay my semester fees?",
        "What should I do if I lose my ID card?",
    ],
)

demo.launch(share=True, inline=True)