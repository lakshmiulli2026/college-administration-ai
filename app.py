
import os
import glob
import gradio as gr

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_chroma import Chroma


# =====================================
# 1. LOAD API KEY
# =====================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Check your .env file."
    )


# =====================================
# 2. PROJECT SETTINGS
# =====================================

DATA_FOLDER = "data"
DB_FOLDER = "chroma_db"


# =====================================
# 3. INITIALIZE GEMINI MODELS
# =====================================

print("\nInitializing Gemini models...", flush=True)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=API_KEY
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=API_KEY,
    temperature=0,
    timeout=60,
    max_retries=1
)

print("Gemini models initialized.", flush=True)


# =====================================
# 4. LOAD PDF DOCUMENTS
# =====================================

def load_pdfs():

    print("\nLoading PDF documents...", flush=True)

    pdf_files = glob.glob(
        os.path.join(DATA_FOLDER, "*.pdf")
    )

    if not pdf_files:
        raise ValueError(
            "No PDF files found inside the data folder."
        )

    documents = []

    for pdf_file in pdf_files:

        try:

            loader = PyPDFLoader(pdf_file)

            pages = loader.load()

            for page in pages:
                page.metadata["source"] = os.path.basename(
                    pdf_file
                )

            documents.extend(pages)

            print(
                "Loaded:",
                os.path.basename(pdf_file),
                flush=True
            )

        except Exception as error:

            print(
                "PDF loading error:",
                pdf_file,
                error,
                flush=True
            )

    if not documents:
        raise ValueError(
            "No readable text found in PDF files."
        )

    print(
        "Total PDF pages loaded:",
        len(documents),
        flush=True
    )

    return documents


# =====================================
# 5. SPLIT DOCUMENTS INTO CHUNKS
# =====================================

def split_documents(documents):

    print("\nSplitting documents...", flush=True)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    print(
        "Total chunks:",
        len(chunks),
        flush=True
    )

    if not chunks:
        raise ValueError("No text chunks were created.")

    return chunks


# =====================================
# 6. CREATE VECTOR DATABASE
# =====================================

def create_vector_database():

    documents = load_pdfs()

    chunks = split_documents(documents)

    print(
        "\nCreating ChromaDB vector database...",
        flush=True
    )

    database = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_FOLDER
    )

    print(
        "Vector database created successfully!",
        flush=True
    )

    return database


# =====================================
# 7. PREPARE DATABASE
# =====================================

vector_db = create_vector_database()


# =====================================
# 8. UNAVAILABLE INFORMATION RESPONSE
# =====================================

UNAVAILABLE_MESSAGE = (
    "This information is not available in the provided "
    "college documents. Please contact the college administration."
)


# =====================================
# 9. ANSWER STUDENT QUESTIONS
# =====================================

def answer_question(message, history):

    if not message or not message.strip():

        return "Please enter a question."

    try:

        print(
            "\n================================",
            flush=True
        )

        print(
            "NEW QUESTION:",
            message,
            flush=True
        )

        # Search relevant PDF content

        print(
            "STEP 1: Searching PDF documents...",
            flush=True
        )

        relevant_docs = vector_db.similarity_search(
            message,
            k=3
        )

        print(
            "STEP 2: PDF search completed.",
            flush=True
        )

        if not relevant_docs:

            return UNAVAILABLE_MESSAGE

        # Extract relevant context

        context = "\n\n".join(
            doc.page_content
            for doc in relevant_docs
        )

        print(
            "STEP 3: Preparing Gemini prompt...",
            flush=True
        )

        prompt = f"""
You are a College Administration AI Assistant.

Answer the student's question using ONLY the
information provided in the context below.

Rules:

1. Do not use outside knowledge.
2. Do not invent college information.
3. If the answer is not available in the context,
   reply exactly:

{UNAVAILABLE_MESSAGE}

4. Give clear and simple answers.
5. Do not assume missing dates, fees, names or rules.
6. If the question is unrelated to college administration,
   give the same unavailable-information response.

College Documents Context:

{context}

Student Question:

{message}

Answer:
"""

        # Call Gemini

        print(
            "STEP 4: Sending question to Gemini...",
            flush=True
        )

        response = llm.invoke(prompt)

        print(
            "STEP 5: Gemini response received.",
            flush=True
        )

        # Extract response text

        content = response.content

        if isinstance(content, str):

            answer = content

        elif isinstance(content, list):

            text_parts = []

            for block in content:

                if isinstance(block, dict):

                    if block.get("type") == "text":

                        text_parts.append(
                            block.get("text", "")
                        )

            answer = "\n".join(text_parts)

        else:

            answer = str(content)

        answer = answer.strip()

        if not answer:

            answer = UNAVAILABLE_MESSAGE

        # Get source PDF names

        sources = sorted({

            doc.metadata.get(
                "source",
                "Unknown PDF"
            )

            for doc in relevant_docs

        })

        final_answer = (
            f"{answer}\n\n"
            f"Source PDF(s): {', '.join(sources)}"
        )

        print(
            "STEP 6: Answer successfully generated.",
            flush=True
        )

        print(
            "================================\n",
            flush=True
        )

        return final_answer

    except Exception as error:

        print(
            "\nQUESTION PROCESSING ERROR:",
            repr(error),
            flush=True
        )

        return (
            "Sorry, something went wrong while processing "
            "your question. Please check the terminal for "
            "the exact error and try again."
        )


# =====================================
# 10. GRADIO CHAT INTERFACE
# =====================================

demo = gr.ChatInterface(

    fn=answer_question,

    title="College Administration AI Assistant",

    description=(
        "Ask questions about college admission, fees, "
        "attendance, examinations and student services. "
        "Answers are based on the provided PDF documents."
    )

)


# =====================================
# 11. LAUNCH APPLICATION
# =====================================

if __name__ == "__main__":

    print(
        "\nStarting College Administration AI Assistant...",
        flush=True
    )

    demo.queue(default_concurrency_limit=2)

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860
    )
