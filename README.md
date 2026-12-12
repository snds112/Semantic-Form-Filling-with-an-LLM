# 🏷️ TagFill: Local-First Form Anonymization and Filling

TagFill is a privacy-preserving, local-first tool designed to process, anonymize, and auto-fill administrative forms (French and Arabic). It uses local Large Language Models (LLMs) to replace personal data with [user_tag] placeholders, stores the extracted data in an encrypted local profile, and automatically fills out future forms using those saved tags.

The project also includes a robust evaluation pipeline, an OCR tool for scanned documents, and a synthetic profile generator for testing.

# 👥 Group Members:
- Manamani Soundous
- Abbad Lamisse

# 🛠️ Installation & Dependencies
## Python Dependencies 

Clone the repository and install the required Python packages:

``
git clone https://github.com/your-username/tagfill.git
cd tagfill
pip install -r requirements.txt
``

## System Dependencies

Some components require external software that cannot be installed via pip.

- Poppler (Required for pdf2image / OCR):

    Ubuntu/Debian: ``sudo apt-get install poppler-utils``

    macOS: ``brew install poppler``

    Windows: ``Download Poppler for Windows and add the bin folder to your system PATH.``

- Ollama (Required for local LLM tagging):
Ollama is a standalone application, not a Python package.

    Linux/macOS: ``Run curl -fsSL https://ollama.com/install.sh | sh``

    Windows: ``Download from ollama.com``

    Fedora/RHEL: ``sudo dnf install ollama``

After installing Ollama, pull the required model:

``ollama pull llama3``

(Make sure the Ollama background service is running before using the app).

# 🚀 How to Run the Commands
## To Run the Streamlit App (The Main Interface)

Start the local web application:

``streamlit run tagfill_app.py``

Open your browser to http://localhost:8501. Create a passphrase, and you can start uploading PDFs to extract or fill.


## To Tag Forms via Command Line (llm_tagger.py)

- If you want to batch-process filled forms using the command line instead of the UI:

 Using local Ollama
 
``python llm_tagger.py --provider ollama --in forms_filled --out out_llama3``

Using Google Gemini (requires GEMINI_API_KEY environment variable)

``export GEMINI_API_KEY="your_api_key_here"``

``python llm_tagger.py --provider gemini --in forms_filled --out out_gemini``

## To Evaluate Tagging Performance (evaluate.py)

Compare the model's output against your hand-made ground truth:


``python evaluate.py --pred out_llama3 --ref tagged_forms --gt ground_truth.csv --name llama3``

## To Extract Text from Scanned Forms (ocr_pipeline.py)

If you have image-based PDFs or raw images that need text extraction:


``python ocr_pipeline.py path/to/forms/ path/to/output_text/``

(Note: The first run will download ~300MB of OCR models).

## To Generate Synthetic Test Profiles (profile_generator.py)

Generate fake Algerian profiles to test the filling logic:

Generate 20 synthetic profiles and save to profiles.json

``python profile_generator.py 20 profiles.json``
