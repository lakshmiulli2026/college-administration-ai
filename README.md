# College Administration AI Assistant

## Project Description
College Administration AI Assistant is an AI-powered application that answers college-related questions using uploaded college PDF documents.

## Features
- Answers admission-related questions.
- Provides fee structure information.
- Explains college rules and student services.
- Answers examination-related questions.
- Provides attendance and leave policy information.
- Uses AI to answer questions from PDF documents.
- Provides answers based on the available documents.

## Technologies Used
- Python
- Gradio
- LangChain
- Google Gemini AI
- ChromaDB
- PDF Documents

## How to Run the Project

1. Clone or download this repository.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file and add your Gemini API key:

```text
GEMINI_API_KEY=your_api_key
```

4. Run the application:

```bash
python app.py
```

5. Open the local URL displayed in the terminal.

## Project Files
- `app.py` – Main application.
- `data/` – College PDF documents.
- `requirements.txt` – Required Python packages.
- `.gitignore` – Files excluded from GitHub.

## Note
The application provides information based on the uploaded college documents.
