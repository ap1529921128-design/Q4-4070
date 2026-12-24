@echo off
chcp 65001 >nul
title Q4-4070 - Chat
"%~dp0q4-4070.exe" chat
if errorlevel 1 pause
