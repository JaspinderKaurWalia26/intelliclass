# 🎓 IntelliClass: An AI-Powered System for Smart Attendance and Intelligent Assistance

> An intelligent classroom attendance platform that uses **Face Recognition**, **Voice Recognition**, and **AI Assistants** to automate and manage student attendance — built with Streamlit and powered by Groq LLMs.

---

## ✨ Features

### 👨‍🏫 For Teachers
- **Face Attendance** — Upload one or multiple classroom photos; the AI scans and marks students present/absent automatically
- **Voice Attendance** — Record classroom audio to identify students by voice
- **Manage Subjects** — Create subjects with a code and section; share via QR code or invite link
- **Attendance Records** — View per-session records with present/absent breakdown
- **AI Assistant** — Chat with an LLM agent that queries your real attendance data (defaulters, stats, per-student records)

### 👨‍🎓 For Students
- **Face ID Login** — Students log in by taking a selfie; no password required
- **Auto Registration** — New students register by capturing their face and optionally recording their voice
- **Attendance Dashboard** — View personal attendance % across all enrolled subjects
- **AI Study Room** — RAG-powered chatbot that answers questions from uploaded study materials (PDFs)
- **Join via Link** — Enroll into a subject instantly using a teacher-shared QR/join-code link

---

## 🧠 AI & ML Pipelines

| Pipeline | Technology | Purpose |
|----------|-----------|---------|
| Face Recognition | `dlib` + `face_recognition` + `scikit-learn` | Identify students from classroom photos |
| Voice Recognition | `Resemblyzer` + `librosa` | Identify students from audio recordings |
| AI Assistant (Teacher) | `LangChain` + `Groq` (LLaMA) + custom tools | Agentic chatbot with DB tool-calling, input/output guardrails |
| AI Study Room (Student) | RAG pipeline with `ChromaDB` + `sentence-transformers` + `Groq` | Answer questions from uploaded PDFs |

---

## 🏗️ Project Structure

```
intelliclass/
├── app.py                          # Main entry point, Streamlit page routing
├── requirements.txt
├── .env                            # GROQ_API_KEY
├── .streamlit/
│   └── secrets.toml                # Supabase URL & Key
└── src/
    ├── ui/
    │   └── base_layout.py          # Global CSS styling & theming
    ├── database/
    │   ├── config.py               # Supabase client initialization
    │   └── db.py                   # All DB operations (CRUD for teachers, students, subjects, attendance)
    ├── screens/
    │   ├── home_screen.py          # Landing page (Teacher / Student selection)
    │   ├── teacher_screen.py       # Teacher dashboard (4 tabs)
    │   └── student_screen.py       # Student dashboard (Face login + 2 tabs)
    ├── pipelines/
    │   ├── face_pipeline.py        # Face embedding extraction & attendance prediction
    │   ├── voice_pipeline.py       # Voice embedding extraction & speaker matching
    │   ├── ai_pipeline.py          # LangChain agent with tools + guardrails (Teacher AI)
    │   └── rag_pipeline.py         # RAG pipeline for Student Study Room
    ├── components/
    │   ├── dialog_add_photo.py         # Photo upload dialog
    │   ├── dialog_attendance_results.py # Attendance result display
    │   ├── dialog_auto_enroll.py        # Auto-enroll via join-code URL
    │   ├── dialog_create_subject.py     # Create new subject
    │   ├── dialog_enroll.py             # Enroll student in subject
    │   ├── dialog_share_subject.py      # Share subject QR/link
    │   ├── dialog_voice_attendance.py   # Voice attendance dialog
    │   ├── header.py                    # Reusable header component
    │   ├── footer.py                    # Reusable footer component
    │   └── subject_card.py              # Subject card UI component
    └── utils/
        └── logger.py               # Centralized logging setup
```

---

## 🗄️ Database Schema (Supabase)

| Table | Key Columns |
|-------|------------|
| `teachers` | `teacher_id`, `username`, `password` (bcrypt hashed), `name` |
| `students` | `student_id`, `name`, `face_embedding` (128-d), `voice_embedding` (256-d) |
| `subjects` | `subject_id`, `subject_code`, `name`, `section`, `teacher_id` |
| `subject_students` | `subject_id`, `student_id` (enrollment join table) |
| `attendance_logs` | `student_id`, `subject_id`, `is_present`, `timestamp` |

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/JaspinderKaurWalia26/ai_attendance_system
cd ai_attendance_system
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the root directory:
```env
GROQ_API_KEY=your_groq_api_key_here
```

Create `.streamlit/secrets.toml`:
```toml
SUPABASE_URL="your_supabase_project_url"
SUPABASE_KEY="your_supabase_publishable_key"
```

### 4. Set up Supabase
Create the following tables in your Supabase project using the schema described above. Enable Row Level Security as needed.

### 5. Run the app
```bash
streamlit run app.py
```

---

## 🔑 Key Dependencies

```
streamlit          # Web UI framework
dlib-bin           # Face detection & 128-d face descriptor
face_recognition   # Face encoding utilities
resemblyzer        # 256-d voice embeddings (speaker verification)
librosa            # Audio processing
opencv-python-headless  # Image processing
groq               # Groq LLM API client
langchain          # LLM agent framework
langchain-groq     # Groq integration for LangChain
chromadb           # Vector database for RAG
sentence-transformers   # Text embeddings for RAG
torch + torchvision     # Deep learning backend
supabase           # Cloud database client
bcrypt             # Password hashing
segno              # QR code generation
pypdf              # PDF parsing for Study Room
```

---

## 🔒 Security Notes

- Passwords are hashed with **bcrypt** before storage — plaintext is never saved
- The AI Assistant has a **3-tier input guardrail** (length check → keyword filter → LLM classifier) to block off-topic queries
- An **output guardrail** validates subject codes in LLM responses against real DB data to prevent hallucinations
- API keys should **never** be committed to version control — use `.env` and `.streamlit/secrets.toml` (both gitignored)

---

## 📱 How It Works

### Teacher Flow
1. Register / Login with username & password
2. Create a subject (name, code, section)
3. Share the subject link/QR with students
4. Upload classroom photos → AI runs face recognition → attendance auto-marked
5. Optionally take voice attendance by recording classroom audio
6. View attendance records and chat with the AI Assistant for insights

### Student Flow
1. Take a selfie → AI matches face → logged in instantly
2. New students register by capturing face + optional voice sample
3. Join a subject via shared QR code or join-code URL
4. View personal attendance dashboard
5. Upload PDFs to AI Study Room and ask questions

---