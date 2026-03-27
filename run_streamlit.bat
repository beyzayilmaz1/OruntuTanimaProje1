@echo off
cd /d "%~dp0"
echo Model egitimi ve metrikler (bir kez veya guncelleme icin)...
python scripts\train_clinical_pipeline.py
echo.
echo Streamlit baslatiliyor: http://localhost:8501
python -m streamlit run diabetes-streamlit-app\app.py
