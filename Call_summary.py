import os
import streamlit as st
from docx import Document
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from io import BytesIO
from docx import Document
import re

def markdown_to_docx(summary_text: str) -> BytesIO:
    doc = Document()
    lines = summary_text.split("\n")

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Section labels
        if line.lower().startswith("meeting notes"):
            doc.add_heading("Meeting notes", level=1)
            continue
        if line.lower().startswith("follow-up tasks"):
            doc.add_heading("Follow-up tasks", level=1)
            continue

        # Bullet points
        if line.startswith("- ") or line.startswith("• "):
            text = line[2:].strip() if line.startswith("- ") else line[1:].strip()

            # Detect **Title**: Narrative
            match = re.match(r"\*\*(.+?)\*\*[:\-]?\s*(.*)", text)
            if match:
                title, rest = match.groups()
                p = doc.add_paragraph(style="List Bullet")
                run = p.add_run(title.strip())
                run.bold = True
                if rest:
                    p.add_run(f": {rest}")
            else:
                doc.add_paragraph(text, style="List Bullet")

        else:
            doc.add_paragraph(line)

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


def get_groq_key() -> str:
    key = st.secrets["GROQ_API_KEY"]
    if not key:
        raise RuntimeError("Groq API key not found. Please set GROQ_API_KEY environment variable.")
    return key

def get_gemini_key() -> str:
    key = st.secrets["Gemini_API_KEY"]
    if not key:
        raise RuntimeError("Google Gemini API key not found. Please set GOOGLE_API_KEY environment variable.")
    return key

def make_llm(provider: str, model_name: str):
    """Return LLM client based on provider."""
    if provider == "Groq":
        return ChatGroq(
            groq_api_key=get_groq_key(),
            model=model_name,
            temperature=0.0,
        )
    elif provider == "Google Gemini":
        return ChatGoogleGenerativeAI(
            google_api_key=get_gemini_key(),
            model=model_name,
            temperature=0.0,
        )
    else:
        raise ValueError("Invalid provider selected.")

SHORT_SUMMARY_PROMPT = """
You are an AI assistant tasked with creating a professional business summary from the following meeting transcript. 

⚠️ RULES:
- Write a narrative summary of about 200–250 words, covering all important outcomes, updates, and decisions.
- Focus ONLY on business-relevant content: updates, progress, blockers, feature implementations, deployments, QA/testing, decisions, and next steps.
- Completely IGNORE chit-chat, greetings, personal discussions, jokes, or off-topic conversations.
- After the narrative, provide 8–10 bullet points highlighting the most important details.
- Each bullet must be concise, max 40 words.
- Do not repeat information between the narrative and bullet points — narrative is high-level, bullets are detailed highlights.

📌 OUTPUT FORMAT (strict):
Meeting Notes (Summary):
[Write the narrative paragraph here]

Key Highlights:
- Point 1
- Point 2
- Point 3
...
"""

def generate_short_summary(transcript: str, provider: str, model_name: str) -> str:
    llm = make_llm(provider, model_name)
    prompt = SHORT_SUMMARY_PROMPT + "\n\nTranscript:\n" + transcript
    try:
        return llm.invoke(prompt).content.strip()
    except Exception as e:
        return f"⚠️ Error while generating short summary: {str(e)}"


STRICT_SUMMARY_PROMPT = """
You are an AI assistant tasked with creating a professional meeting summary in 150 words in the style of Read.ai.

⚠️ CRITICAL FILTERING RULES:
- Focus ONLY on business-relevant content: updates, decisions, feature implementations, deployments, QA/testing progress, blockers, and next steps.
- IGNORE all unrelated conversations such as greetings, holidays, festivals, personal chatter, jokes, or off-topic comments.

📌 OUTPUT FORMAT (very strict):

Meeting notes:
- **[Concise Topic Title]**: Narrative-style description of the discussion, progress, decisions, and updates. Keep it business-focused and detailed.
- **[Next Topic Title]**: Narrative description...
- Add as many bullets as needed for distinct topics.

Follow-up tasks:
- **[Task Title]**: Task details (Responsible Person) – Status: Planned/In Progress/Done/To be Planned
- **[Next Task Title]**: Task details (Responsible Person) – Status: ...
- Each task must always include the responsible person and a clear status.

Here is the meeting transcript to analyze:

{transcript}

Generate only business-relevant notes and follow-up tasks in the exact structure above.
"""

def chunk_text(text, max_chars=6000):
    paragraphs = text.split("\n")
    chunks, current_chunk = [], ""

    for para in paragraphs:
        if len(current_chunk) + len(para) < max_chars:
            current_chunk += para + "\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para + "\n"
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

def generate_call_summary(transcript: str, provider: str, model_name: str) -> str:
    llm = make_llm(provider, model_name)
    def _invoke(txt: str) -> str:
        prompt = STRICT_SUMMARY_PROMPT.replace("{transcript}", txt)
        try:
            return llm.invoke(prompt).content.strip()
        except Exception as e:
            return f"⚠️ Error while summarizing chunk: {str(e)}"

    if len(transcript) < 6000:
        return _invoke(transcript)

    chunks = chunk_text(transcript, max_chars=6000)
    partial_summaries = [_invoke(chunk) for chunk in chunks]
    final_prompt = f"""
    You are consolidating multiple partial meeting summaries into one comprehensive summary.

    INSTRUCTIONS:
    - Keep only two sections: "Meeting notes:" and "Follow-up tasks:" (no ### or emojis).
    - In each section, every entry MUST be a bullet point:
    • For Meeting notes: - **[Concise Topic Title]**: narrative in one or two sentences.
    • For Follow-up tasks: - **[Task Title]**: task details (Owner) – Status: Planned/In Progress/Done/To be Planned
    - Do not output paragraphs without bullets.
    - Do not use markdown headings (###, ##). Only "Meeting notes:" and "Follow-up tasks:" labels.
    - Exclude irrelevant/personal discussions.

    PARTIAL SUMMARIES:
    { "\n\n".join([f"=== PART {i+1} ===\n{summary}" for i, summary in enumerate(partial_summaries)]) }

    Now produce one final professional summary following exactly this format.
    """

    return llm.invoke(final_prompt).content.strip()

st.set_page_config(page_title="📞 Call Summary Generator", page_icon="📝", layout="wide")
st.title("📞 Meeting Call Summary Generator")

with st.sidebar:
    with st.expander("⚙️ LLM Settings", expanded=False):
        provider = st.radio("Choose LLM Provider:", ["Groq", "Google Gemini"])
        if provider == "Groq":
            model_name = st.selectbox("Select Model:", ["llama-3.3-70b-versatile", "llama3-70b-8192"])
        else:
            model_name = st.selectbox("Select Model:", ["gemini-2.5-flash", "gemini-1.5-pro"])

uploaded = st.file_uploader("Upload transcript (.txt/.md/.docx)", type=["txt", "md", "docx"])
default_text = ""

if uploaded is not None:
    if uploaded.name.endswith(".docx"):
        doc = Document(uploaded)
        default_text = "\n".join([para.text for para in doc.paragraphs])
    else:
        default_text = uploaded.read().decode("utf-8", errors="ignore")

transcript = st.text_area("Paste the meeting transcript:", value=default_text, height=150)

col1, col2 = st.columns(2)

summary_md = None
short_summary = None
generated_type = None

with col1:
    if st.button("✨ Generate Structured Summary", type="primary", use_container_width=True):
        generated_type = "structured"

with col2:
    if st.button("⚡ Generate Short Summary", use_container_width=True):
        generated_type = "short"

if generated_type:
    if not transcript.strip():
        st.warning("⚠️ Please provide a transcript before generating a summary.")
    else:
        with st.spinner(f"Generating {generated_type} summary..."):
            try:
                if generated_type == "structured":
                    summary_md = generate_call_summary(transcript, provider, model_name)
                    final_text = summary_md
                else:
                    short_summary = generate_short_summary(transcript, provider, model_name)
                    final_text = short_summary

                st.success(f"✅ {generated_type.capitalize()} summary generated!")

                # Download button
                docx_file = markdown_to_docx(final_text)
                st.download_button(
                    "⬇️ Download Summary (DOCX)",
                    data=docx_file,
                    file_name="call_summary.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True
                )

            except Exception as e:
                st.error(f"Error generating {generated_type} summary: {str(e)}")


