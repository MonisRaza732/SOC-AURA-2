@echo off
echo ========================================
echo   SOC-AURA 2.0 - Installer
echo   Ransomware Kill-Chain Reasoning System
echo ========================================
echo.
echo Installing Python dependencies...
pip install -r requirements.txt
echo.
echo ========================================
echo   Installation Complete!
echo   Run: streamlit run app.py
echo ========================================
pause
