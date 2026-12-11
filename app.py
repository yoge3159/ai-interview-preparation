import os
import io
import re
import uuid
import streamlit as st
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

from datetime import datetime
from xml.sax.saxutils import escape

from langchain_groq import ChatGroq
from langchain_core.prompts import (
    ChatPromptTemplate,
    PromptTemplate,
    MessagesPlaceholder
)
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory

from pydantic import BaseModel, Field
from typing import List

from pypdf import PdfReader
from docx import Document

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Interview Preparation",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 AI Interview Preparation System")

st.write(
    "Prepare for technical interviews using your Job Description "
    "or simply enter a job role."
)


# --------------------------------------------------
# GROQ LLM
# --------------------------------------------------

@st.cache_resource
def get_llm():

    api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing in Streamlit secrets.")

    return ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=api_key,
        temperature=0.3,
        max_tokens=6000
    )


# --------------------------------------------------
# PYDANTIC OUTPUT SCHEMAS
# --------------------------------------------------

class RoleAnalysis(BaseModel):

    job_role: str = Field(description="Identified job role")

    technical_skills: List[str] = Field(
        description="Required technical skills"
    )

    tools_and_technologies: List[str] = Field(
        description="Tools and technologies"
    )

    responsibilities: List[str] = Field(
        description="Job responsibilities"
    )

    interview_topics: List[str] = Field(
        description="Important interview topics"
    )


class InterviewQuestion(BaseModel):

    question: str

    answer: str

    explanation: str

    example: str

    difficulty: str

    category: str


class InterviewPack(BaseModel):

    job_role: str

    questions: List[InterviewQuestion]


# --------------------------------------------------
# EXTRACT TEXT FROM UPLOADED JD
# --------------------------------------------------

def extract_jd_text(uploaded_file):

    extension = uploaded_file.name.split(".")[-1].lower()

    text = ""

    if extension == "pdf":

        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))

        for page in reader.pages:
            text += page.extract_text() or ""

    elif extension == "docx":

        document = Document(
            io.BytesIO(uploaded_file.getvalue())
        )

        for paragraph in document.paragraphs:
            text += paragraph.text + "\n"

    elif extension == "txt":

        text = uploaded_file.getvalue().decode("utf-8")

    else:
        raise ValueError("Upload a PDF, DOCX or TXT file.")

    if not text.strip():
        raise ValueError(
            "No readable text found. Scanned PDFs require OCR."
        )

    return text.strip()


# --------------------------------------------------
# ROLE ANALYSIS CHAIN
# --------------------------------------------------

def analyse_role(llm, job_role, jd_text):

    parser = PydanticOutputParser(
        pydantic_object=RoleAnalysis
    )

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are an experienced technical recruiter.

            Analyse the Job Description or job role.

            Identify:
            - Job role
            - Technical skills
            - Tools and technologies
            - Responsibilities
            - Interview topics

            Do not invent requirements unsupported by the JD.
            If only a job role is given, use reasonable role-specific
            expectations.

            {format_instructions}
            """
        ),

        (
            "human",
            """
            Job Role: {job_role}

            Job Description:
            {jd_text}
            """
        )

    ])

    chain = prompt | llm | parser

    return chain.invoke({

        "job_role": job_role,

        "jd_text": jd_text or "No JD provided.",

        "format_instructions": parser.get_format_instructions()

    })


# --------------------------------------------------
# INTERVIEW QUESTION GENERATION
# --------------------------------------------------

def generate_interview_questions(
    llm,
    role_analysis,
    level,
    number_of_questions
):

    parser = PydanticOutputParser(
        pydantic_object=InterviewPack
    )

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a senior technical interviewer.

            Generate interview questions for the given role.

            Requirements:
            1. Generate the requested number of questions.
            2. Cover important technical skills.
            3. Include conceptual and practical questions.
            4. Include scenario-based questions.
            5. Give interview-ready answers.
            6. Explain answers in beginner-friendly language.
            7. Give one practical example per question.
            8. Include difficulty and category.
            9. Avoid repeated questions.
            10. Keep answers to 1-3 sentences, explanations to 1-2
                sentences, and examples to at most 2 sentences.
            11. Include every required field for every question and finish
                the complete JSON response without markdown fences.

            {format_instructions}
            """
        ),

        (
            "human",
            """
            Job Role: {job_role}

            Technical Skills: {technical_skills}

            Tools: {tools}

            Responsibilities: {responsibilities}

            Interview Topics: {topics}

            Preparation Level: {level}

            Number of Questions: {number_of_questions}
            """
        )

    ])

    chain = prompt | llm | parser

    return chain.invoke({

        "job_role": role_analysis.job_role,

        "technical_skills": ", ".join(
            role_analysis.technical_skills
        ),

        "tools": ", ".join(
            role_analysis.tools_and_technologies
        ),

        "responsibilities": ", ".join(
            role_analysis.responsibilities
        ),

        "topics": ", ".join(
            role_analysis.interview_topics
        ),

        "level": level,

        "number_of_questions": number_of_questions,

        "format_instructions": parser.get_format_instructions()

    })


# --------------------------------------------------
# REVISION NOTES
# --------------------------------------------------

def generate_revision_notes(llm, role_analysis, level):

    prompt = PromptTemplate(

        input_variables=[
            "job_role",
            "technical_skills",
            "interview_topics",
            "level"
        ],

        template="""
        You are an expert interview preparation coach.

        Create useful revision notes.

        Job Role: {job_role}

        Technical Skills: {technical_skills}

        Interview Topics: {interview_topics}

        Level: {level}

        Include:
        1. Important concepts and definitions.
        2. Practical examples.
        3. Important formulas where relevant.
        4. Common interview mistakes.
        5. Quick revision points.

        Organise the notes topic-wise.
        Give two examples for important concepts wherever relevant.
        """
    )

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({

        "job_role": role_analysis.job_role,

        "technical_skills": ", ".join(
            role_analysis.technical_skills
        ),

        "interview_topics": ", ".join(
            role_analysis.interview_topics
        ),

        "level": level

    })


# --------------------------------------------------
# MOCK INTERVIEW WITH SQL HISTORY
# --------------------------------------------------

def get_session_history(session_id):

    history_db = Path(__file__).resolve().parent / "interview_history.db"

    return SQLChatMessageHistory(

        session_id=session_id,

        connection=f"sqlite:///{history_db.as_posix()}"

    )


def create_mock_interviewer(llm):

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a professional technical interviewer.

            Job Role: {job_role}

            Required Skills: {skills}

            Conduct a realistic mock interview.

            Rules:
            1. Ask one question at a time.
            2. Evaluate the candidate's answer.
            3. Identify correct and incorrect points.
            4. Explain the correct answer.
            5. Give a score out of 10.
            6. Ask the next relevant question.
            7. Adjust difficulty based on performance.
            8. Remember conversation history.
            9. Give an overall performance summary when asked.

            Be direct and useful.
            """
        ),

        MessagesPlaceholder(variable_name="history"),

        (
            "human",
            "{input}"
        )

    ])

    chain = prompt | llm | StrOutputParser()

    return RunnableWithMessageHistory(

        chain,

        get_session_history,

        input_messages_key="input",

        history_messages_key="history"

    )


# --------------------------------------------------
# PDF REPORT
# --------------------------------------------------

def safe_pdf_text(text):

    text = escape(str(text))

    text = re.sub(
        r"\*\*(.*?)\*\*",
        r"<b>\1</b>",
        text
    )

    text = text.replace("\n", "<br/>")

    return text


def generate_pdf(role_analysis, interview_pack, revision_notes):

    buffer = io.BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.darkblue
        )
    )

    story = []

    story.append(
        Paragraph(
            "AI INTERVIEW PREPARATION REPORT",
            styles["ReportTitle"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            f"<b>Job Role:</b> {safe_pdf_text(role_analysis.job_role)}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Generated:</b> {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph("1. ROLE ANALYSIS", styles["Heading1"])
    )

    sections = [

        ("Technical Skills", role_analysis.technical_skills),

        ("Tools and Technologies", role_analysis.tools_and_technologies),

        ("Responsibilities", role_analysis.responsibilities),

        ("Interview Topics", role_analysis.interview_topics)

    ]

    for heading, items in sections:

        story.append(Paragraph(heading, styles["Heading2"]))

        for item in items:

            story.append(
                Paragraph(
                    "• " + safe_pdf_text(item),
                    styles["BodyText"]
                )
            )

        story.append(Spacer(1, 8))

    story.append(PageBreak())

    story.append(
        Paragraph(
            "2. INTERVIEW QUESTIONS AND ANSWERS",
            styles["Heading1"]
        )
    )

    for index, question in enumerate(
        interview_pack.questions,
        start=1
    ):

        story.append(
            Paragraph(
                f"Question {index}: {safe_pdf_text(question.question)}",
                styles["Heading2"]
            )
        )

        story.append(
            Paragraph(
                f"<b>Category:</b> {safe_pdf_text(question.category)}",
                styles["BodyText"]
            )
        )

        story.append(
            Paragraph(
                f"<b>Difficulty:</b> {safe_pdf_text(question.difficulty)}",
                styles["BodyText"]
            )
        )

        for label, value in [
            ("Answer", question.answer),
            ("Explanation", question.explanation),
            ("Example", question.example)
        ]:

            story.append(
                Paragraph(
                    f"<b>{label}:</b> {safe_pdf_text(value)}",
                    styles["BodyText"]
                )
            )

            story.append(Spacer(1, 6))

        story.append(Spacer(1, 12))

    story.append(PageBreak())

    story.append(
        Paragraph("3. QUICK REVISION NOTES", styles["Heading1"])
    )

    for line in revision_notes.split("\n"):

        line = line.strip()

        if not line:
            story.append(Spacer(1, 5))
            continue

        if line.startswith("#"):

            heading = line.lstrip("#").strip()

            story.append(
                Paragraph(
                    safe_pdf_text(heading),
                    styles["Heading2"]
                )
            )

        else:

            story.append(
                Paragraph(
                    safe_pdf_text(line),
                    styles["BodyText"]
                )
            )

        story.append(Spacer(1, 4))

    pdf.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# --------------------------------------------------
# USER INTERFACE
# --------------------------------------------------

with st.sidebar:

    st.header("Interview Settings")

    level = st.selectbox(
        "Preparation Level",
        ["Beginner", "Intermediate", "Advanced"]
    )

    number_of_questions = st.slider(
        "Number of Questions",
        min_value=5,
        max_value=30,
        value=15
    )

    st.caption("Upload a JD or enter a role to begin.")


st.subheader("1. Provide Job Details")

uploaded_file = st.file_uploader(
    "Upload Job Description",
    type=["pdf", "docx", "txt"]
)

job_role = st.text_input(
    "Enter Job Role",
    placeholder="Example: Data Analyst, Data Scientist, AI Engineer"
)

if st.button("Generate Interview Preparation", type="primary"):

    if not uploaded_file and not job_role.strip():

        st.error("Upload a JD or enter a job role.")

    else:

        try:

            with st.spinner("Connecting to Groq..."):

                llm = get_llm()

            with st.spinner("Reading Job Description..."):

                jd_text = (
                    extract_jd_text(uploaded_file)
                    if uploaded_file else ""
                )

            with st.spinner("Analysing job role and required skills..."):

                role_analysis = analyse_role(
                    llm,
                    job_role,
                    jd_text
                )

            with st.spinner("Generating interview questions..."):

                interview_pack = generate_interview_questions(
                    llm,
                    role_analysis,
                    level,
                    number_of_questions
                )

            with st.spinner("Preparing revision notes..."):

                revision_notes = generate_revision_notes(
                    llm,
                    role_analysis,
                    level
                )

            st.session_state.role_analysis = role_analysis

            st.session_state.interview_pack = interview_pack

            st.session_state.revision_notes = revision_notes

            st.session_state.mock_session_id = str(uuid.uuid4())

            st.session_state.preparation_ready = True

            st.success("Interview preparation generated successfully!")

        except Exception as error:

            st.error(f"Something went wrong: {error}")


# --------------------------------------------------
# DISPLAY GENERATED CONTENT
# --------------------------------------------------

if st.session_state.get("preparation_ready", False):

    role_analysis = st.session_state.role_analysis

    interview_pack = st.session_state.interview_pack

    revision_notes = st.session_state.revision_notes

    tab1, tab2, tab3, tab4 = st.tabs([

        "Role Analysis",

        "Interview Q&A",

        "Revision Notes",

        "Mock Interview"

    ])


    # ROLE ANALYSIS TAB

    with tab1:

        st.header(role_analysis.job_role)

        st.subheader("Technical Skills")

        st.write(role_analysis.technical_skills)

        st.subheader("Tools and Technologies")

        st.write(role_analysis.tools_and_technologies)

        st.subheader("Responsibilities")

        st.write(role_analysis.responsibilities)

        st.subheader("Interview Topics")

        st.write(role_analysis.interview_topics)


    # INTERVIEW QUESTIONS TAB

    with tab2:

        st.header("Interview Questions and Answers")

        for index, question in enumerate(
            interview_pack.questions,
            start=1
        ):

            with st.expander(
                f"Q{index}. {question.question}"
            ):

                st.caption(
                    f"{question.category} | {question.difficulty}"
                )

                st.markdown("### Answer")

                st.write(question.answer)

                st.markdown("### Explanation")

                st.write(question.explanation)

                st.markdown("### Practical Example")

                st.write(question.example)


    # REVISION NOTES TAB

    with tab3:

        st.header("Quick Revision Notes")

        st.markdown(revision_notes)


    # MOCK INTERVIEW TAB

    with tab4:

        st.header("Practice Your Interview")

        llm = get_llm()

        mock_interviewer = create_mock_interviewer(llm)

        session_id = st.session_state.mock_session_id

        skills = ", ".join(role_analysis.technical_skills)

        history = get_session_history(session_id)

        for message in history.messages:

            role = (
                "assistant"
                if message.type == "ai"
                else "user"
            )

            with st.chat_message(role):
                st.markdown(message.content)

        if prompt_text := st.chat_input("Type your answer here..."):

            with st.chat_message("user"):
                st.markdown(prompt_text)

            with st.spinner("Interviewer is evaluating your answer..."):

                try:

                    response = mock_interviewer.invoke(

                        {
                            "job_role": role_analysis.job_role,

                            "skills": skills,

                            "input": prompt_text
                        },

                        config={
                            "configurable": {
                                "session_id": session_id
                            }
                        }

                    )

                    with st.chat_message("assistant"):
                        st.markdown(response)

                    st.rerun()

                except Exception as error:

                    st.error(f"Mock interview error: {error}")


    # PDF DOWNLOAD

    st.divider()

    st.subheader("Download Your Interview Report")

    try:

        pdf_data = generate_pdf(
            role_analysis,
            interview_pack,
            revision_notes
        )

        st.download_button(

            label="📄 Download Interview Preparation PDF",

            data=pdf_data,

            file_name="AI_Interview_Preparation.pdf",

            mime="application/pdf"

        )

    except Exception as error:

        st.error(f"PDF generation failed: {error}")