@echo off
chcp 65001 >nul
title Q4-4070 - API 8464
"%~dp0q4-4070.exe" serve
if errorlevel 1 pause
