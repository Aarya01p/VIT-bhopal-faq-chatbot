---
title: VIT Bhopal University RAG FAQ Chatbot
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# VIT Bhopal University — RAG FAQ Chatbot

An AI-powered college FAQ chatbot built with **Retrieval-Augmented Generation (RAG)**, **FAISS**, **Sentence Transformers**, **`Qwen2.5-1.5B-Instruct`**, and **Gradio**.

Instead of relying on simple keyword matching, this chatbot converts questions into semantic embeddings, retrieves the most relevant FAQs from a vector database, and uses an open-source LLM to generate concise, grounded answers strictly from the dataset.

---

## Features

- **True RAG Pipeline:** Semantic retrieval (`all-MiniLM-L6-v2` + `FAISS`) paired with a free, local instruction-tuned LLM (`Qwen/Qwen2.5-1.5B-Instruct`) — no paid API keys required.
- **Grounded Answers (Anti-Hallucination):** The system prompt forces the LLM to answer *only* from retrieved FAQ context, and greedy decoding (`do_sample=False`) keeps responses factual.
- **Source Citations:** Every answer displays the matched FAQ IDs and similarity scores (e.g., `[Sources: FAQ #13 (0.82)]`).
- **Graceful Handling of Blank & Out-of-Scope Questions:**
  - Unrelated queries below the similarity threshold are politely rejected.
  - Questions whose answers are blank in the CSV are flagged honestly instead of making up policies.
- **Interactive Web UI:** Clean chat interface powered by **Gradio** with example prompts.
- **Free Cloud Deployment:** Ready to deploy on **Kaggle** or **Hugging Face Spaces** (no GPU required on the free 16 GB RAM CPU tier).

---

## Architecture

```mermaid
flowchart LR
    U[Student Question] --> E[Sentence Transformer<br/>all-MiniLM-L6-v2]
    E --> F[(FAISS Vector DB<br/>350 FAQ Embeddings)]
    F --> T{Score >= Threshold?}
    T -- No --> R[Polite Fallback Message]
    T -- Yes --> C[Top-3 FAQ Context]
    C --> L[LLM<br/>Qwen2.5-1.5B-Instruct]
    L --> A[Grounded Answer + Source IDs]
```

---

## Dataset Summary

- **File:** `vit_bhopal_faq.csv`
- **Rows:** 350 FAQs across 32 categories (Admissions, Academics, FFCS, VTOP, Attendance, Examinations, Results, Registration, Hostel, Mess, Wi-Fi, Laundry, Transport, Medical, Security, Placements, Library, Student Services, ID Card, Fees, Scholarships, NPTEL, Clubs, Events, Sports, Discipline, Academic Regulations, Faculty, Projects, Research, Innovation, Laboratories)
- **Columns:** `ID`, `Category`, `Question`, `Answer`, `Keywords`
- **Data Cleaning Notes:**
  - 8 rows have blank `Answer` entries (IDs `5, 9, 29, 64, 72, 74, 75, 79`) — explicitly marked as *"Not available in the dataset"* so the LLM does not fabricate details.
  - 1 row has a blank `Keywords` entry (ID `3`) — filled safely with an empty string.
  - Trailing source tags such as `(Vellore Institute of Technology)`, `(VIT Admissions)`, and `(VIT Blogs)` are stripped during preprocessing.

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | `faiss-cpu` (`IndexFlatIP` on L2-normalized vectors) |
| LLM | `Qwen/Qwen2.5-1.5B-Instruct` (`transformers` + `torch`) |
| Data Processing | `pandas`, `numpy` |
| Web Interface | `gradio` |

---

## Project Structure

```text
vit-bhopal-chatbot/
├── app.py                # Full RAG pipeline + Gradio web app
├── requirements.txt      # Python dependencies
├── vit_bhopal_faq.csv    # FAQ dataset (350 rows)
└── README.md             # Project documentation & HF Space config
```

---

## Getting Started

### 1. Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/vit-bhopal-chatbot.git
cd vit-bhopal-chatbot
pip install -r requirements.txt
python app.py
```

Open the local URL printed in your terminal (usually `http://127.0.0.1:7860`).

### 2. Run on Kaggle

1. Create a new Kaggle Notebook.
2. Enable **Internet: ON** in the right sidebar (**Accelerator: GPU T4 x2** recommended for faster responses).
3. Upload `vit_bhopal_faq.csv` via **+ Add Input**.
4. Set `FILE_PATH` in the script to your `/kaggle/input/...` path and run the cells.
5. Launch Gradio with `demo.launch(share=True, inline=True)` to get a temporary public `.gradio.live` link.

### 3. Deploy on Hugging Face Spaces (Free Permanent Website)

1. Create a new **Space** on [Hugging Face](https://huggingface.co/spaces) with **SDK: Gradio** and **Hardware: CPU basic (free)**.
2. Upload `app.py`, `requirements.txt`, `vit_bhopal_faq.csv`, and this `README.md`.
3. Wait a few minutes for the build to complete — your app will be live at:
   `https://huggingface.co/spaces/YOUR_USERNAME/vit-bhopal-chatbot`

*(Optional: Use a GitHub Actions workflow with an `HF_TOKEN` repository secret to auto-sync pushes from GitHub `main` to your Hugging Face Space.)*

---

## Sample Questions to Try

- *"Where is VIT Bhopal located?"*
- *"What is FFCS and can I choose my own faculty?"*
- *"Is JEE Main accepted for admission?"* *(tests blank-answer handling)*
- *"How do I pay my semester fees?"*
- *"What should I do if I lose my ID card?"*
- *"What is the weather on Mars?"* *(tests out-of-scope rejection)*

---

## Limitations & Disclaimer

- Responses are generated solely from the included FAQ dataset and may not reflect the latest university policy updates. Always verify official rules, deadlines, and fees on **VTOP** or directly with the **VIT Bhopal University** office.
- On Hugging Face's free **CPU basic** tier, replies typically take **5–15 seconds** (first load after inactivity takes ~1–2 minutes). For faster responses, enable a GPU or connect to a hosted inference API (e.g., Groq or Gemini).

---

## Future Improvements

- Add official answers for the 8 blank FAQ rows in the dataset.
- Add hybrid retrieval (BM25/TF-IDF + FAISS) and reranking for even higher precision.
- Add multi-turn conversation memory and category filters in the UI.
- Optionally switch generation to a fast API backend for sub-second responses on free CPU hosting.

---

## Author

**YOUR_NAME**
- GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- Live Demo: [Hugging Face Space](https://huggingface.co/spaces/YOUR_USERNAME/vit-bhopal-chatbot)

## License

This project is open-source and available under the [MIT License](LICENSE).