# 🎓 College Query ChatBot

An AI-powered chatbot that helps students quickly find answers to common college-related queries. It leverages **LangChain**, **LLMs**, and document indexing to provide relevant and contextual responses from college data.

---

## 🚀 Features

* ✅ Answer student queries about college information
* ✅ Uses **LangChain** for natural language understanding
* ✅ Indexes documents for fast and relevant query responses
* ✅ Built with **Python** and **Streamlit** for an interactive interface
* ✅ Modular structure for easy extension

---

## 📂 Project Structure

```
College_Query_ChatBot/
│── app.py              # Main Streamlit app to run the chatbot  
│── build_index.py      # Script to build the knowledge index  
│── requirements.txt    # Project dependencies  
│── data/               # Folder containing source documents (college info, FAQs, etc.)  
│── index/              # Generated index files for query processing  
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/kumarvarun3162/College_Query_ChatBot.git
cd College_Query_ChatBot
```

### 2️⃣ Create a Virtual Environment (Optional but Recommended)

```bash
python -m venv venv
source venv/bin/activate   # On Mac/Linux
venv\Scripts\activate      # On Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Add Your Data

Place your college documents (FAQs, brochures, policies, etc.) inside the `data/` folder.

### 5️⃣ Build the Index

```bash
python build_index.py
```

### 6️⃣ Run the ChatBot

```bash
streamlit run app.py
```

---

## 🛠️ Tech Stack

* **Python 3.8+**
* **Streamlit** – Web UI
* **LangChain** – LLM framework
* **FAISS / GPT Index** – Document indexing & retrieval
* **OpenAI API / HuggingFace Models** – LLM backend

---

## 📸 Demo

*(Add screenshots or GIFs of your chatbot interface here once available)*
