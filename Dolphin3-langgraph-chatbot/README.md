# 🐬 Dolphin3 LangGraph Chatbot

This is my **first conversational AI project**, built using [LangGraph](https://langgraph.langchain.com/) and the open-source **Dolphin3** LLM from [Ollama](https://ollama.ai/).

It includes:

- A simple **CLI version** (`chatbot.py`)
- A **Gradio web UI version** (`gradio_app.py`)

This project is intentionally simple, serving as a starting point to learn about LLMs, LangGraph, and building chat interfaces.

---

## 🚀 Features

- **Graph-based state management** (LangGraph)
- **Open-source Dolphin3 model**
- **Interactive CLI loop**
- **Clean Gradio web chat UI**

---

## 📂 Folder Structure

```
.
├── chatbot.py         # CLI chatbot (terminal)
├── gradio_app.py      # Gradio web UI
├── requirements.txt   # Dependencies
├── LICENSE            # MIT License
└── README.md          # Project description
```

---

## ⚙️ Installation

1. **Install dependencies:**

   ```sh
   pip install -r requirements.txt
   ```

2. **Install the Dolphin3 model:**
   ```sh
   ollama pull dolphin3
   ```

---

## 💻 How To Run

### Run CLI Version (terminal):

```sh
python chatbot.py
```

You will see:

```
Insert your message:
```

Type your message and press Enter.

---

### Run Gradio Web Version:

```sh
python gradio_app.py
```

This will start a web server and show a link like:

```
Running on http://127.0.0.1:7860
```

Open the link in your browser to chat with the bot.

---

## 📝 Notes About This Code

❗ **Important:**
Some comments in the code are leftover notes or possible mistakes from learning. For example, you may see imports like:

```python
from dotenv import load_dotenv
```

---

## 📄 License

This project is licensed under the MIT License.
