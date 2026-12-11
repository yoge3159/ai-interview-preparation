# AI Interview Preparation System

An end-to-end, LLM-powered interview preparation and mock interview assistant built with **LangChain**, **Groq** (`openai/gpt-oss-120b`), and **Pydantic**. Given a target job role and/or an uploaded Job Description (`.pdf`, `.docx`, `.txt`), the system extracts key requirements, generates tailored technical Q&A with code examples, compiles topic-wise revision notes, conducts an interactive scored mock interview, and exports a formatted PDF study guide.

---

## Features

- **Multi-Format Job Description Parsing:** Extracts text from uploaded `.pdf` (`pypdf`), `.docx` (`python-docx`), or `.txt` files, or operates directly from a user-supplied job role.
- **Structured Role Analysis:** Uses Pydantic schemas (`RoleAnalysis`) to extract technical skills, tools/technologies, core responsibilities, and key interview topics.
- **Custom Interview Q&A Generator:** Generates 1–50 role-specific questions calibrated to **Beginner**, **Intermediate**, or **Advanced** difficulty, complete with concise answers, explanations, and practical code examples (`InterviewPack`).
- **Quick Revision Notes:** Produces structured, topic-wise study notes highlighting key definitions, formulas, practical examples, and common interview mistakes.
- **Interactive Mock Interview with Memory:** Conducts a one-question-at-a-time live technical interview using `ChatPromptTemplate` and `MessagesPlaceholder`, grading answers out of 10, providing feedback, and adjusting difficulty dynamically.
- **Persistent Chat History & PDF Export (Full Notebook):** Saves mock interview conversations to SQLite (`SQLChatMessageHistory`)—with optional Google Drive mounting—and compiles all generated material into a downloadable A4 PDF report via `reportlab`.

---

## Project Variants

This repository/notebook supports three deployment formats covered in the project:

1. **Full Google Colab Notebook (`Gen_AI_Project_1.ipynb`):** Complete pipeline including SQLite conversation persistence, Google Drive backup, and ReportLab PDF report generation.
2. **Simplified Single-Script Colab Version:** Lightweight, in-memory version using `llm.with_structured_output(...)` and Python list history for fast execution.
3. **Streamlit Web App (`app.py`):** Interactive web interface with sidebar configuration, tabbed study materials, and a `st.chat_message` mock interview UI.

---

## Tech Stack

- **LLM & Orchestration:** `langchain-core`, `langchain-groq`, `langchain-community` (`openai/gpt-oss-120b` via Groq API)[cite: 1]
- **Structured Outputs:** `pydantic`[cite: 1]
- **Document Processing:** `pypdf`, `python-docx`[cite: 1]
- **Persistence & Export:** `sqlalchemy` (SQLite), `reportlab` (PDF generation)[cite: 1]
- **UI / Runtime:** Google Colab or `streamlit`[cite: 1]

---

## Setup & Installation

### 1. Prerequisites
- Python 3.9+
- A **Groq API Key** (get one from [console.groq.com](https://console.groq.com))

### 2. Install Dependencies
For the **Full Notebook** (with SQLite & PDF export):
```bash
pip install -U langchain-core langchain-groq langchain-community pydantic sqlalchemy pypdf python-docx reportlab
