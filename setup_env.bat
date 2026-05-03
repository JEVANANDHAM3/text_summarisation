@echo off
echo ============================================
echo   Document Summarizer - Environment Setup
echo ============================================
echo.

REM Create virtual environment
echo [1/4] Creating virtual environment...
python -m venv .venv
echo       Done.
echo.

REM Activate virtual environment
echo [2/4] Activating virtual environment...
call .venv\Scripts\activate.bat
echo       Done.
echo.

REM Install dependencies
echo [3/4] Installing dependencies...
pip install -r requirements.txt
echo       Done.
echo.

REM Download NLTK data
echo [4/4] Downloading NLTK data...
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
echo       Done.
echo.

echo ============================================
echo   Setup Complete!
echo   To run the app:
echo     1. .venv\Scripts\activate
echo     2. streamlit run app.py
echo ============================================
pause
