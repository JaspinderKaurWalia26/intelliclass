import json
import re
from difflib import SequenceMatcher
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from src.database.config import supabase
from src.database.db import get_teacher_subjects, get_attendance_for_teacher, get_all_students
from src.utils.logger import setup_logger

logger = setup_logger("ai_pipeline")
load_dotenv()


def _clean_parsed_arguments(args: dict) -> dict:
    """Cleans parsed arguments, limiting length and deduplicating word repetitions."""
    if not isinstance(args, dict):
        return {}
    cleaned = {}
    for k, v in args.items():
        if isinstance(v, str):
            # Strip trailing quotes, braces, brackets and whitespace that might be leftover from truncation/repair
            v_clean = re.sub(r'["\'\}\]\s]+$', '', v)
            # Limit the query length to prevent embedding/token limit issues
            if len(v_clean) > 200:
                v_clean = v_clean[:200].strip()
            words = v_clean.split()
            seen_words = []
            for word in words:
                if len(seen_words) > 0 and word == seen_words[-1]:
                    continue
                seen_words.append(word)
            v_clean = " ".join(seen_words)
            cleaned[k] = v_clean
        else:
            cleaned[k] = v
    return cleaned


def _parse_arguments_safely(raw_args: str) -> dict:
    """Safely parses JSON arguments from LLM output, handling unterminated/truncated formats."""
    if not raw_args:
        return {}
    
    raw_args_stripped = raw_args.strip()
    
    # 1. Attempt standard JSON parsing
    try:
        parsed = json.loads(raw_args_stripped)
        if isinstance(parsed, dict):
            return _clean_parsed_arguments(parsed)
    except json.JSONDecodeError:
        pass

    # 2. Attempt to repair truncated/unterminated JSON by appending closing quotes/braces
    repairs = [
        raw_args_stripped + '"}}',
        raw_args_stripped + '"}',
        raw_args_stripped + '}',
        raw_args_stripped + ']',
    ]
    for repaired_str in repairs:
        try:
            parsed = json.loads(repaired_str)
            if isinstance(parsed, dict):
                return _clean_parsed_arguments(parsed)
        except json.JSONDecodeError:
            continue

    # 3. Fallback to regex extraction for the "query" key
    query_match = re.search(r'"query"\s*:\s*"(.*)', raw_args_stripped)
    if query_match:
        val = query_match.group(1)
        val_clean = re.sub(r'["\'\}\]\s]+$', '', val)
        val_clean = val_clean.replace('\\"', '"').replace('\\\\', '\\')
        return _clean_parsed_arguments({"query": val_clean})

    return {}


# Guardrail Model Configuration
# Uses Groq's smallest/fastest model exclusively for guardrail calls so the
# added latency is under ~150 ms — virtually imperceptible to the end user.
_GUARDRAIL_MODEL = "llama-3.1-8b-instant"


def _run_input_guardrail(query: str, api_key: str, history: list = None) -> bool:
    """
    INPUT GUARDRAIL — 3-tier hybrid classifier (keyword → fuzzy → LLM).

    Tier 1 (0 ms)   — Keyword ALLOW-LIST: clear attendance/academic terms pass instantly.
    Tier 1.5 (0 ms) — Fuzzy matching: catch typos of allowed keywords.
    Tier 2 (0 ms)   — Keyword BLOCK-LIST: obvious off-topic terms are blocked instantly.
    Tier 3 (~100 ms) — LLM fallback: only truly ambiguous queries hit the Groq 8B model.

    Returns:
        True  → query is in-scope  (proceed to main agent loop)
        False → query is out-of-scope (block and return a canned reply)
    """
    q = query.lower().strip()

    # ------------------------------------------------------------------
    # TIER 1 — Instant ALLOW (0 ms): clear attendance / academic keywords
    # ------------------------------------------------------------------
    _ALLOW_KEYWORDS = [
        "attendance", "student", "subject", "class", "defaulter", "absent",
        "present", "enroll", "enrolled", "percentage", "stats", "summary",
        "record", "report", "below", "above", "threshold", "total",
        "classes held", "session", "who", "which", "how many", "list", "show",
        "hello", "hi", "hey", "thanks", "thank you",
        "good morning", "good afternoon", "good evening", "bye", "goodbye",
        "syllabus", "course", "material", "policy", "guideline", "grading",
        "exam", "question", "test", "quiz", "definition", "concept", "chapter",
        "unit", "topic", "lecture", "slide", "handout",
        "pdf", "file", "document", "upload", "uploaded", "notes", "textbook",
        "slides", "book", "paper"
    ]
    if any(re.search(r'\b' + re.escape(kw) + r'\b', q) for kw in _ALLOW_KEYWORDS):
        logger.info(f"[INPUT GUARDRAIL] TIER-1 ALLOW (keyword) for: '{q[:80]}'")
        return True

    # ------------------------------------------------------------------
    # TIER 1.5 — Fuzzy matching (0 ms): catch typos via difflib
    # Threshold 0.72 catches common misspellings like:
    #   "stunet"   → "student"   (0.769)
    #   "stuengt"  → "student"   (0.857)
    #   "defauler" → "defaulter" (0.941)
    # ------------------------------------------------------------------
    for word in q.split():
        if len(word) < 4:
            continue  # Skip short words — too many false positives
        for kw in _ALLOW_KEYWORDS:
            if SequenceMatcher(None, word, kw).ratio() >= 0.72:
                logger.info(f"[INPUT GUARDRAIL] TIER-1.5 ALLOW (fuzzy) for: '{word}' -> '{kw}'")
                return True

    # ------------------------------------------------------------------
    # TIER 2 — Instant BLOCK (0 ms): clearly off-topic keywords
    # ------------------------------------------------------------------
    _BLOCK_KEYWORDS = [
        "weather", "forecast", "temperature", "rain", "sunny",
        "recipe", "cook", "food", "restaurant", "meal",
        "movie", "film", "netflix", "song", "music", "spotify",
        "stock", "crypto", "bitcoin", "price", "market",
        "python", "javascript", "code", "programming", "algorithm",
        "game", "play", "sports", "cricket", "football",
        "politics", "election", "president", "minister",
        "translate", "translation", "joke", "funny", "meme",
    ]
    if any(kw in q for kw in _BLOCK_KEYWORDS):
        logger.info(f"[INPUT GUARDRAIL] TIER-2 BLOCK (keyword) for: '{q[:80]}'")
        return False

    # ------------------------------------------------------------------
    # TIER 3 — LLM fallback (~100 ms): only for ambiguous queries
    # ------------------------------------------------------------------
    logger.info(f"[INPUT GUARDRAIL] TIER-3 LLM check for ambiguous query: '{q[:80]}'")
    
    history_str = ""
    if history:
        # Format the last few turns (up to 4 messages) to provide conversation context
        recent_history = history[-4:]
        history_str = "Recent conversation history:\n"
        for msg in recent_history:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = msg.get("content", "")
            history_str += f"{role}: {content}\n"
        history_str += "\n"

    classification_prompt = (
        "You are a strict query classifier for an AI Teaching Assistant and student attendance management system. "
        "Decide if the user's latest message is related to student attendance, subject enrollment, "
        "academic stats, course materials (like syllabus, grading rules, class policies, lecture notes, textbook chapters), "
        "uploaded PDF/documents, exam/practice questions, or greetings.\n\n"
        f"{history_str}"
        f"Latest User message: \"{query}\"\n\n"
        "Reply with ONLY '1' if related (or if it is a follow-up question/request in context to the history), '0' if completely unrelated."
    )
    try:
        guardrail_llm = ChatGroq(
            api_key=api_key,
            model=_GUARDRAIL_MODEL,
            temperature=0,
            max_tokens=1,
        )
        guardrail_response = guardrail_llm.invoke([HumanMessage(content=classification_prompt)])
        verdict = guardrail_response.content.strip()
        logger.info(f"[INPUT GUARDRAIL] TIER-3 verdict: '{verdict}' for: '{q[:80]}'")
        return verdict != "0"
    except Exception as guardrail_error:
        # Fail open — never silently drop a legitimate attendance question
        logger.warning(f"[INPUT GUARDRAIL] TIER-3 LLM call failed (defaulting to allow): {guardrail_error}")
        return True


def _run_output_guardrail(response_text: str, real_db_output: str, api_key: str) -> str:
    """
    OUTPUT GUARDRAIL — Hallucination detector for subject codes.

    Extracts subject codes that were actually returned by the database tools
    and removes any lines from the final LLM response that reference codes
    which were NOT present in the real data — preventing fabricated subjects
    from reaching the user.

    Returns the cleaned response string.
    """
    # Extract codes actually returned by DB tools (e.g. CS101, MATH202)
    real_codes = set(re.findall(r'\b[A-Z]{2,6}\d{2,4}\b', real_db_output))

    if not real_codes:
        # No subject codes in DB output — nothing to validate against; pass through
        logger.info("[OUTPUT GUARDRAIL] No subject codes in DB output — skipping code check.")
        return response_text

    # Extract all codes mentioned in the LLM's final response
    mentioned_codes = set(re.findall(r'\b[A-Z]{2,6}\d{2,4}\b', response_text))
    hallucinated_codes = mentioned_codes - real_codes

    if not hallucinated_codes:
        logger.info(f"[OUTPUT GUARDRAIL] All {len(mentioned_codes)} subject code(s) verified against DB.")
        return response_text

    logger.warning(f"[OUTPUT GUARDRAIL] Detected hallucinated code(s): {hallucinated_codes}. Stripping from response.")

    # Remove lines that contain a hallucinated subject code
    cleaned_lines = []
    for line in response_text.splitlines():
        line_codes = set(re.findall(r'\b[A-Z]{2,6}\d{2,4}\b', line))
        if line_codes & hallucinated_codes:
            logger.debug(f"[OUTPUT GUARDRAIL] Removed line: '{line.strip()}'")
            continue
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines).strip()
    if not cleaned:
        cleaned = "I retrieved your subject data from the database. Let me know if you need any specific breakdown."
    return cleaned


def get_defaulter_students(teacher_id, threshold=75):
    """Returns students whose attendance is below the threshold percentage for the teacher's subjects."""
    try:
        threshold = float(threshold)
    except (ValueError, TypeError):
        threshold = 75.0
    logger.info(f"get_defaulter_students called for Teacher ID: {teacher_id}, threshold: {threshold}%")
    attendance_records = get_attendance_for_teacher(teacher_id)
    if not attendance_records:
        logger.warning(f"No attendance records found for Teacher ID: {teacher_id}")
        return "No attendance records found."

    # Count unique class sessions per subject using timestamps to get true total classes held
    subject_total_classes = {}
    for record in attendance_records:
        sub_name = record['subjects']['name']
        ts = record.get('timestamp')
        if sub_name not in subject_total_classes:
            subject_total_classes[sub_name] = set()
        if ts:
            subject_total_classes[sub_name].add(ts)

    subject_total_classes = {sub: len(ts_set) for sub, ts_set in subject_total_classes.items()}

    attendance_records_list = []
    for attendance_record in attendance_records:
        attendance_records_list.append({
            "Subject": attendance_record['subjects']['name'],
            "Student ID": attendance_record['student_id'],
            "is_present": bool(attendance_record.get('is_present', False))
        })
    attendance_dataframe = pd.DataFrame(attendance_records_list)

   # Build a lookup mapping student ID to name from the full students table
    all_students_records = get_all_students()
    student_id_to_name_map = {student_record['student_id']: student_record['name'] for student_record in all_students_records}

    attendance_dataframe['Student Name'] = attendance_dataframe['Student ID'].map(student_id_to_name_map)

    # Aggregate total classes attended per student per subject
    attendance_summary_dataframe = attendance_dataframe.groupby(['Subject', 'Student Name']).agg(
        attended=('is_present', 'sum')
    ).reset_index()

    # Guard against division by zero for subjects with no recorded sessions
    attendance_summary_dataframe['total'] = attendance_summary_dataframe['Subject'].map(lambda s: max(1, subject_total_classes.get(s, 1)))
    attendance_summary_dataframe['percentage'] = (attendance_summary_dataframe['attended'] / attendance_summary_dataframe['total']) * 100
    defaulter_students_dataframe = attendance_summary_dataframe[attendance_summary_dataframe['percentage'] < threshold]

    if defaulter_students_dataframe.empty:
        logger.info(f"No defaulter students found below {threshold}% threshold.")
        return f"No students have attendance below {threshold}%."

    defaulters_report_text = f"Students with attendance below {threshold}%:\n"
    for _, defaulter_row in defaulter_students_dataframe.iterrows():
        defaulters_report_text += f"- {defaulter_row['Student Name']} in {defaulter_row['Subject']}: {defaulter_row['percentage']:.1f}% ({defaulter_row['attended']}/{defaulter_row['total']})\n"

    logger.info(f"Found {len(defaulter_students_dataframe)} defaulter student(s).")
    return defaulters_report_text


def get_all_student_attendance_records(teacher_id):
    """Returns the attendance percentage and class counts of all students across all subjects taught by the teacher."""
    logger.info(f"get_all_student_attendance_records called for Teacher ID: {teacher_id}")
    attendance_records = get_attendance_for_teacher(teacher_id)
    if not attendance_records:
        logger.warning(f"No attendance records found for Teacher ID: {teacher_id}")
        return "No attendance records found."

    # Count unique class sessions per subject using timestamps to get true total classes held
    subject_total_classes = {}
    for record in attendance_records:
        sub_name = record['subjects']['name']
        ts = record.get('timestamp')
        if sub_name not in subject_total_classes:
            subject_total_classes[sub_name] = set()
        if ts:
            subject_total_classes[sub_name].add(ts)

    subject_total_classes = {sub: len(ts_set) for sub, ts_set in subject_total_classes.items()}

    attendance_records_list = []
    for attendance_record in attendance_records:
        attendance_records_list.append({
            "Subject": attendance_record['subjects']['name'],
            "Student ID": attendance_record['student_id'],
            "is_present": bool(attendance_record.get('is_present', False))
        })
    attendance_dataframe = pd.DataFrame(attendance_records_list)

    # Build a lookup mapping student ID to name from the full students table
    all_students_records = get_all_students()
    student_id_to_name_map = {student_record['student_id']: student_record['name'] for student_record in all_students_records}

    attendance_dataframe['Student Name'] = attendance_dataframe['Student ID'].map(student_id_to_name_map)

    # Aggregate total classes attended per student per subject
    attendance_summary_dataframe = attendance_dataframe.groupby(['Subject', 'Student Name']).agg(
        attended=('is_present', 'sum')
    ).reset_index()

    # Guard against division by zero for subjects with no recorded sessions
    attendance_summary_dataframe['total'] = attendance_summary_dataframe['Subject'].map(lambda s: max(1, subject_total_classes.get(s, 1)))
    attendance_summary_dataframe['percentage'] = (attendance_summary_dataframe['attended'] / attendance_summary_dataframe['total']) * 100

    report_text = "Here is the list of all student attendance records:\n"
    for _, row in attendance_summary_dataframe.iterrows():
        report_text += f"- {row['Student Name']} in {row['Subject']}: {row['percentage']:.1f}% ({row['attended']}/{row['total']})\n"

    logger.info(f"Found {len(attendance_summary_dataframe)} student record(s).")
    return report_text


def get_subject_attendance_stats(teacher_id):
    """Returns enrollment count and total classes held for every subject taught by the teacher."""
    logger.info(f"get_subject_attendance_stats called for Teacher ID: {teacher_id}")
    teacher_subjects_list = get_teacher_subjects(teacher_id)
    if not teacher_subjects_list:
        logger.warning(f"No subjects found for Teacher ID: {teacher_id}")
        return "You have not created any subjects yet."

    subjects_stats_report_text = "Here are your subject stats:\n"
    for subject_record in teacher_subjects_list:
        subjects_stats_report_text += f"- {subject_record['name']} ({subject_record['subject_code']}): {subject_record['total_students']} students enrolled, {subject_record['total_classes']} total classes held.\n"

    logger.info(f"Returned stats for {len(teacher_subjects_list)} subjects.")
    return subjects_stats_report_text


def get_enrolled_students(teacher_id, subject_code):
    """Returns names of all students enrolled in a subject, matched by code or name (case-insensitive)."""
    logger.info(f"get_enrolled_students called for Teacher ID: {teacher_id}, subject code/name: '{subject_code}'")
    teacher_subjects_list = get_teacher_subjects(teacher_id)

    # Match subject by code or name to support flexible teacher input
    matched_subject_record = next((
        subject_record for subject_record in teacher_subjects_list
        if subject_record['subject_code'].lower() == subject_code.lower()
        or subject_record['name'].lower() == subject_code.lower()
    ), None)

    if not matched_subject_record:
        logger.warning(f"Subject with code/name '{subject_code}' not found for Teacher ID: {teacher_id}")
        return f"Subject '{subject_code}' not found."

    supabase_enrolled_students_response = supabase.table('subject_students').select("*, students(name)").eq('subject_id', matched_subject_record['subject_id']).execute()

    if not supabase_enrolled_students_response.data:
        logger.info(f"No enrolled students found in subject: {matched_subject_record['name']}")
        return f"No students enrolled in {matched_subject_record['name']}."

    enrolled_student_names_list = [
        enrollment_record_row['students']['name']
        for enrollment_record_row in supabase_enrolled_students_response.data
        if enrollment_record_row.get('students')
    ]
    logger.info(f"Retrieved {len(enrolled_student_names_list)} enrolled student(s) for subject {matched_subject_record['name']}.")
    return f"Students enrolled in {matched_subject_record['name']} ({matched_subject_record['subject_code']}): " + ", ".join(enrolled_student_names_list)


def get_student_attendance(teacher_id, student_name):
    """Returns per-subject attendance percentages for a student, matched by partial name (case-insensitive)."""
    logger.info(f"get_student_attendance called for Teacher ID: {teacher_id}, Student Name: '{student_name}'")
    attendance_records = get_attendance_for_teacher(teacher_id)
    if not attendance_records:
        logger.warning(f"No attendance records found for Teacher ID: {teacher_id}")
        return "No attendance records found."

    # Count unique class sessions per subject using timestamps
    subject_total_classes = {}
    for record in attendance_records:
        sub_name = record['subjects']['name']
        ts = record.get('timestamp')
        if sub_name not in subject_total_classes:
            subject_total_classes[sub_name] = set()
        if ts:
            subject_total_classes[sub_name].add(ts)

    subject_total_classes = {sub: len(ts_set) for sub, ts_set in subject_total_classes.items()}

    all_students_records = get_all_students()

    # Partial, case-insensitive name match to handle nicknames or incomplete input
    matched_student_id = None
    matched_student_name = ""
    for student_record in all_students_records:
        if student_name.lower() in student_record['name'].lower():
            matched_student_id = student_record['student_id']
            matched_student_name = student_record['name']
            break

    if not matched_student_id:
        logger.warning(f"Student named '{student_name}' not found in teacher's classes.")
        return f"Student named '{student_name}' not found."

    student_attendance_records_list = []
    for attendance_record in attendance_records:
        if attendance_record['student_id'] == matched_student_id:
            student_attendance_records_list.append({
                "Subject": attendance_record['subjects']['name'],
                "is_present": bool(attendance_record.get('is_present', False))
            })

    if not student_attendance_records_list:
        logger.warning(f"No attendance records found for {matched_student_name} in Teacher {teacher_id}'s subjects.")
        return f"No attendance records found for {matched_student_name} in your subjects."

    student_attendance_dataframe = pd.DataFrame(student_attendance_records_list)
    subject_attendance_summary_dataframe = student_attendance_dataframe.groupby('Subject').agg(
        attended=('is_present', 'sum')
    ).reset_index()

    # Guard against division by zero for subjects with no recorded sessions
    subject_attendance_summary_dataframe['total'] = subject_attendance_summary_dataframe['Subject'].map(lambda s: max(1, subject_total_classes.get(s, 1)))
    subject_attendance_summary_dataframe['percentage'] = (subject_attendance_summary_dataframe['attended'] / subject_attendance_summary_dataframe['total']) * 100

    student_attendance_report_text = f"Attendance for {matched_student_name}:\n"
    for _, attendance_row in subject_attendance_summary_dataframe.iterrows():
        student_attendance_report_text += f"- {attendance_row['Subject']}: {attendance_row['percentage']:.1f}% ({attendance_row['attended']}/{attendance_row['total']})\n"

    logger.info(f"Returned attendance stats for student {matched_student_name}.")
    return student_attendance_report_text


def chat_with_agent(teacher_id, messages, api_key):
    """
    Run an agentic LLM loop for a teacher query, executing attendance tools as needed.
    messages: list of dicts with 'role' (user/assistant) and 'content' keys.

    Guardrails applied:
      1. INPUT  — A fast 8B Groq model classifies the query before the main agent runs.
                  Off-topic queries (weather, general knowledge, etc.) are blocked instantly.
      2. OUTPUT — After the agent finishes, hallucinated subject codes are stripped from
                  the response by comparing against codes actually returned by the DB tools.
    """
    logger.info(f"chat_with_agent started. Teacher ID: {teacher_id}, History length: {len(messages)}")

    # -----------------------------------------------------------------------
    # GUARDRAIL 1 — INPUT: classify the latest user query before doing anything
    # -----------------------------------------------------------------------
    latest_user_query = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            latest_user_query = msg.get("content", "")
            break

    if latest_user_query:
        # Pass preceding history context to help resolve follow-up questions
        history_context = messages[:-1] if len(messages) > 1 else None
        is_in_scope = _run_input_guardrail(latest_user_query, api_key, history_context)
        if not is_in_scope:
            logger.info(f"[INPUT GUARDRAIL] BLOCKED out-of-scope query: '{latest_user_query[:80]}'")
            return (
                "I'm your **Attendance & Course Assistant** 🎓 and I can help with questions about:\n"
                "- Student attendance records, percentages, and defaulters\n"
                "- Subject enrollment & class session stats\n"
                "- Course materials, syllabus policies, grading criteria, and exam questions\n\n"
                "Please ask me something related to your students, subjects, or uploaded materials!"
            )

    # Define tools as closures so they capture teacher_id without needing it as a parameter
    @tool
    def get_defaulter_students_tool(threshold: str = "75") -> str:
        """Returns a list of students whose attendance is below the given threshold percentage. The threshold should be a string representing an integer (e.g. "75")."""
        try:
            val = float(threshold)
        except (ValueError, TypeError):
            val = 75.0
        return get_defaulter_students(teacher_id, val)

    @tool
    def get_subject_attendance_stats_tool() -> str:
        """Returns the overall attendance stats (enrolled students, total classes) for ALL subjects taught by the teacher. Call this tool immediately when the user asks for a summary or stats."""
        return get_subject_attendance_stats(teacher_id)

    @tool
    def get_student_attendance_tool(student_name: str) -> str:
        """Returns the attendance record and percentage for a specific student."""
        return get_student_attendance(teacher_id, student_name)

    @tool
    def get_enrolled_students_tool(subject_code: str) -> str:
        """Returns the list of names of students enrolled in a specific subject."""
        return get_enrolled_students(teacher_id, subject_code)

    @tool
    def get_all_student_attendance_records_tool() -> str:
        """Returns the attendance percentage and class counts of all students across all subjects taught by this teacher. Call this tool when the user asks for all student records, lists of students, or an overall attendance overview."""
        return get_all_student_attendance_records(teacher_id)

    @tool
    def query_course_materials_tool(query: str) -> str:
        """Search and retrieve information from uploaded course materials (syllabus, textbooks, notes, handouts, lesson plans, grading criteria, lecture slides, study documents, etc.) using semantic search. Use this tool whenever the user asks about course topics, syllabus rules, grading, exams, homework, textbook content, study/important questions, definitions, or references 'pdf', 'file', 'document', 'uploaded materials', 'what is it about'. Keep the search query concise, direct, and under 10 words. Do not repeat words or phrases."""
        from src.pipelines.rag_pipeline import ChromaStoreManager
        store = ChromaStoreManager()
        docs = store.retrieve(query, f"teacher_{teacher_id}", top_k=4)
        if not docs:
            return "No matching content found in uploaded course materials."
        context_text = "\n\n".join([
            f"--- Chunk from '{d['metadata']['source']}' Page {d['metadata']['page']} ---\n{d['content']}"
            for d in docs
        ])
        return context_text

    registered_tools_list = [
        get_defaulter_students_tool,
        get_subject_attendance_stats_tool,
        get_student_attendance_tool,
        get_enrolled_students_tool,
        get_all_student_attendance_records_tool,
        query_course_materials_tool
    ]

    chat_groq_llm = ChatGroq(api_key=api_key, model="llama-3.3-70b-versatile", temperature=0)

    # Bind tools so the LLM can request their execution via structured tool_calls
    chat_groq_llm_with_tools = chat_groq_llm.bind_tools(registered_tools_list)

    system_prompt_message_text = (
        "You are a helpful teaching assistant AI. You analyze attendance data and answer questions using uploaded course materials (like syllabi, textbooks, and notes). "
        "For attendance and academic database queries, you MUST use the database query tools. "
        "For questions about course policies, grading rules, exam criteria, syllabus content, lecture schedules, textbook contents, study concepts, definitions, or questions from the files, you MUST use the `query_course_materials_tool` to search the uploaded files. "
        "If the user mentions 'pdf', 'document', 'file', 'materials', or asks 'what is it about', assume they are referring to the uploaded course materials and use the `query_course_materials_tool` to check the files first before giving any generic/general knowledge answers. "
        "You can combine tools if the user asks a hybrid question (e.g., combining attendance thresholds from the syllabus with student records from the database). "
        "If the user's question is completely unrelated to student attendance, subjects, academic statistics, or course materials (e.g., greetings, weather, general knowledge, small talk), DO NOT call any tools. "
        "Instead, directly answer the user in a polite and helpful manner in plain text. "
        "DO NOT ask clarifying questions if a tool can provide the general answer. "
        "Never guess, make up, or hallucinate any student names, subject names, percentages, numbers, or policy/textbook details. "
        "Always rely strictly on the tools to retrieve database and document content. "
        "When calling query_course_materials_tool, provide a search query that is concise, focused, and under 10 words. Do not repeat phrases or get stuck in a loop. "
        "You MUST ALWAYS respond strictly in English."
    )

    # Build the full message history for the LLM
    langchain_messages_list = [SystemMessage(content=system_prompt_message_text)]
    for chat_message_dict in messages:
        if chat_message_dict.get("role") == "user":
            langchain_messages_list.append(HumanMessage(content=chat_message_dict.get("content", "")))
        elif chat_message_dict.get("role") == "assistant":
            langchain_messages_list.append(AIMessage(content=chat_message_dict.get("content", "")))

    # Agentic loop — allows the LLM to chain multiple tool calls across up to 3 rounds
    for retry_attempt in range(3):
        try:
            logger.info(f"Invoking ChatGroq model (Attempt {retry_attempt + 1})")
            chat_groq_response = chat_groq_llm_with_tools.invoke(langchain_messages_list)
        except Exception as api_invocation_error:
            logger.error(f"Error invoking ChatGroq: {api_invocation_error}", exc_info=True)
            exception_message_text = str(api_invocation_error)

            # Groq occasionally returns a malformed generation with a raw <function= tag instead of
            # a proper tool_call object; parse and execute it manually as a fallback
            if "failed_generation" in exception_message_text or "<function=" in exception_message_text:
                logger.info("ChatGroq returned a generation failure, parsing text tags for raw function call fallback...")
                function_tag_regex_matches = list(re.finditer(r'<function=([a-zA-Z0-9_]+)(?:>)?(?:\[\])?\s*\(?\s*({.*?})?\s*\)?\s*(?:>)?(?:</function>)?', exception_message_text))
                if function_tag_regex_matches:
                    parsed_function_name = function_tag_regex_matches[0].group(1).strip()
                    raw_args = function_tag_regex_matches[0].group(2)
                    parsed_function_arguments = _parse_arguments_safely(raw_args)

                    logger.info(f"Parsed fallback function call: '{parsed_function_name}' with args: {parsed_function_arguments}")
                    matched_fallback_tool = next((available_tool for available_tool in registered_tools_list if available_tool.name == parsed_function_name), None)
                    if matched_fallback_tool:
                        try:
                            fallback_tool_invocation_result = matched_fallback_tool.invoke(parsed_function_arguments)
                            fallback_tool_result_content = str(fallback_tool_invocation_result)
                            logger.info(f"Fallback tool '{parsed_function_name}' executed successfully.")
                        except Exception as tool_invocation_exception:
                            fallback_tool_result_content = f"Error executing tool: {tool_invocation_exception}"
                            logger.error(f"Fallback tool '{parsed_function_name}' execution failed: {tool_invocation_exception}", exc_info=True)

                        # Inject the synthetic tool call + result into history so the LLM can continue reasoning
                        langchain_messages_list.append(AIMessage(content="", tool_calls=[{"id": f"fix_id_{retry_attempt}", "name": parsed_function_name, "args": parsed_function_arguments, "type": "tool_call"}]))
                        langchain_messages_list.append(ToolMessage(tool_call_id=f"fix_id_{retry_attempt}", name=parsed_function_name, content=fallback_tool_result_content))
                        continue
            raise api_invocation_error

        # Second hallucination guard: Groq sometimes embeds a raw <function= tag inside the
        # assistant's text content rather than raising an exception or using tool_calls
        if not chat_groq_response.tool_calls and chat_groq_response.content and "<function=" in chat_groq_response.content:
            logger.info("Found raw <function= tag inside assistant text content. Executing as manual fallback.")
            function_tag_regex_matches = list(re.finditer(r'<function=([a-zA-Z0-9_]+)(?:>)?(?:\[\])?\s*\(?\s*({.*?})?\s*\)?\s*(?:>)?(?:</function>)?', chat_groq_response.content))
            if function_tag_regex_matches:
                parsed_function_name = function_tag_regex_matches[0].group(1).strip()
                raw_args = function_tag_regex_matches[0].group(2)
                parsed_function_arguments = _parse_arguments_safely(raw_args)

                logger.info(f"Parsed manually-hallucinated function call: '{parsed_function_name}' with args: {parsed_function_arguments}")
                matched_fallback_tool = next((available_tool for available_tool in registered_tools_list if available_tool.name == parsed_function_name), None)
                if matched_fallback_tool:
                    try:
                        fallback_tool_invocation_result = matched_fallback_tool.invoke(parsed_function_arguments)
                        fallback_tool_result_content = str(fallback_tool_invocation_result)
                        logger.info(f"Manual fallback tool '{parsed_function_name}' executed successfully.")
                    except Exception as tool_invocation_exception:
                        fallback_tool_result_content = f"Error executing tool: {tool_invocation_exception}"
                        logger.error(f"Manual fallback tool '{parsed_function_name}' execution failed: {tool_invocation_exception}", exc_info=True)

                    langchain_messages_list.append(AIMessage(content="", tool_calls=[{"id": f"fix_id_{retry_attempt}", "name": parsed_function_name, "args": parsed_function_arguments, "type": "tool_call"}]))
                    langchain_messages_list.append(ToolMessage(tool_call_id=f"fix_id_{retry_attempt}", name=parsed_function_name, content=fallback_tool_result_content))
                    continue

        # No tool calls remain — LLM has finished reasoning; clean and return the final answer
        if not chat_groq_response.tool_calls:
            # Unescape any double-escaped characters from Groq's output
            cleaned_assistant_response_content = chat_groq_response.content.replace('\\"', '"').replace('\\n', '\n')
            # Strip any unparsed <function= tags to prevent them leaking into the Streamlit UI
            cleaned_assistant_response_content = re.sub(r'<function.*?>', '', cleaned_assistant_response_content, flags=re.DOTALL)
            cleaned_assistant_response_content = re.sub(r'</function>', '', cleaned_assistant_response_content, flags=re.DOTALL)
            cleaned_assistant_response_content = re.sub(r'[a-zA-Z0-9_]+_tool', '', cleaned_assistant_response_content)
            cleaned_assistant_response_content = re.sub(r'\{\}', '', cleaned_assistant_response_content).strip()

            logger.info(f"LLM completed reasoning without tool calls. Returning content (length: {len(cleaned_assistant_response_content)})")
            if not cleaned_assistant_response_content:
                return "I have checked the database. Let me know if you need any further analysis."

            # -------------------------------------------------------------------
            # GUARDRAIL 2 — OUTPUT: strip hallucinated subject codes
            # -------------------------------------------------------------------
            # Collect everything the DB tools actually returned during this session
            real_db_output_parts = [
                msg.content for msg in langchain_messages_list
                if isinstance(msg, ToolMessage)
            ]
            real_db_output_combined = "\n".join(real_db_output_parts)
            cleaned_assistant_response_content = _run_output_guardrail(
                cleaned_assistant_response_content, real_db_output_combined, api_key
            )
            return cleaned_assistant_response_content

        # Append the assistant's tool-call message before executing the requested tools
        langchain_messages_list.append(chat_groq_response)

        # Execute each requested tool and append its result to the message history
        for parsed_tool_call in chat_groq_response.tool_calls:
            invoked_tool_name = parsed_tool_call["name"]
            invoked_tool_arguments = parsed_tool_call["args"]
            logger.info(f"Executing bound tool: '{invoked_tool_name}' with arguments: {invoked_tool_arguments}")
            matched_active_tool = next((available_tool for available_tool in registered_tools_list if available_tool.name == invoked_tool_name), None)
            if matched_active_tool:
                try:
                    tool_invocation_result = matched_active_tool.invoke(invoked_tool_arguments)
                    tool_response_content = str(tool_invocation_result)
                    logger.info(f"Tool '{invoked_tool_name}' completed successfully.")
                except Exception as tool_execution_error:
                    tool_response_content = f"Error executing tool: {tool_execution_error}"
                    logger.error(f"Tool '{invoked_tool_name}' execution failed: {tool_execution_error}", exc_info=True)

                langchain_messages_list.append(ToolMessage(
                    tool_call_id=parsed_tool_call["id"],
                    name=invoked_tool_name,
                    content=tool_response_content
                ))

    # Max retry rounds exceeded — invoke the LLM one final time without tools to force a plain text answer
    logger.warning("Reached max tool execution rounds (3). Executing final model prediction...")
    # Append a synthesis instruction to guide the model to compile a final answer instead of outputting raw arguments
    synthesis_prompt = SystemMessage(content="You have completed all database queries. Now, synthesize all the retrieved database information above (including subjects, student records, and defaulters if applicable) and provide a clear, user-friendly, and beautifully formatted final response to the user in plain text. DO NOT output any raw JSON, tool arguments, or function tags.")
    final_messages = langchain_messages_list + [synthesis_prompt]
    final_chat_groq_response = chat_groq_llm.invoke(final_messages)
    cleaned_assistant_response_content = final_chat_groq_response.content.replace('\\"', '"').replace('\\n', '\n')
    cleaned_assistant_response_content = re.sub(r'<function.*?>', '', cleaned_assistant_response_content, flags=re.DOTALL)
    cleaned_assistant_response_content = re.sub(r'</function>', '', cleaned_assistant_response_content, flags=re.DOTALL)
    cleaned_assistant_response_content = re.sub(r'[a-zA-Z0-9_]+_tool', '', cleaned_assistant_response_content)
    cleaned_assistant_response_content = re.sub(r'\{\}', '', cleaned_assistant_response_content).strip()

    logger.info(f"Completed final agent reasoning. Response content length: {len(cleaned_assistant_response_content)}")
    if not cleaned_assistant_response_content:
        return "I've processed the data. Please let me know if you have any specific questions about it."

    # -----------------------------------------------------------------------
    # GUARDRAIL 2 — OUTPUT (final synthesis path): strip hallucinated codes
    # -----------------------------------------------------------------------
    real_db_output_parts = [
        msg.content for msg in langchain_messages_list
        if isinstance(msg, ToolMessage)
    ]
    real_db_output_combined = "\n".join(real_db_output_parts)
    cleaned_assistant_response_content = _run_output_guardrail(
        cleaned_assistant_response_content, real_db_output_combined, api_key
    )
    return cleaned_assistant_response_content