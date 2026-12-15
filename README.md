# Waqar — Nangarhar University Pashto Chatbot

A warm, friendly student-support chatbot for **Nangarhar University** that answers student questions in **Pashto** using real university documents — so it helps students without inventing facts.

Built by **Ghazali Waqar**, Computer Science student at Taif University.

## Features

- 💬 **Pashto-first chat** — natural, friendly replies in Pashto (Arabic script)
- 📚 **Document-based answers (RAG)** — searches university documents in the `data/` folder (`.txt`, `.docx`, `.pdf`) and answers only from that context
- 🔍 **Semantic search** — Google Gemini embeddings (`gemini-embedding-001`) find the most relevant document chunks for each question
- 🖼️ **Photo support** — can show professor, faculty, and campus photos from the `images/` folder
- ⚡ **Streaming answers** — replies appear word by word, like ChatGPT
- 🧠 **Conversation memory** — understands follow-up questions from earlier messages
- 🛡️ **Honest answers** — if the information is not in the documents, the chatbot says so and suggests checking [nu.edu.af](https://nu.edu.af) or the university office
- 🔐 **Safe API key handling** — the key is read from Streamlit secrets / environment variables, never hardcoded

## Tech Stack

| Part | Technology |
| --- | --- |
| Web app | [Streamlit](https://streamlit.io) |
| Language model | Google Gemini |
| Embeddings | `gemini-embedding-001` |
| Vector math | NumPy |
| Document reading | python-docx, pypdf |

## How It Works

1. University documents are placed in the `data/` folder.
2. The app splits them into searchable chunks and embeds them with Gemini.
3. When a student asks a question, the most relevant chunks are retrieved.
4. Gemini answers in Pashto using only that retrieved context — with photos when relevant.

## Run It Locally

```bash
pip install -r requirements.txt
streamlit run main.py
```

You will need a Google Gemini API key. Add it through Streamlit secrets or an environment variable — never commit it to GitHub.

## Project Structure

```text
Waqar/
├── main.py            # Streamlit chatbot app
├── requirements.txt   # Python dependencies
├── data/              # University documents (.txt, .docx, .pdf)
└── images/            # Professor, faculty, and campus photos
```

## Author

**Ghazali Waqar** — Computer Science student, Taif University, Saudi Arabia.
From Nangarhar, Afghanistan.

> If this project helps you, please give it a ⭐ on GitHub.
