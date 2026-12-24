@echo off
setlocal
if not defined Q4_IQ3_DIR set "Q4_IQ3_DIR=%~dp0models"
chcp 65001 >nul
title Q4-4070 - Agent - API 8464
"%~dp0q4-4070.exe" serve --model "%Q4_IQ3_DIR%\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" --ple "%Q4_IQ3_DIR%\ngram\Qwen4-35B-A3B-ngram-Q8_0.gguf" --draft dflash2 --ctx 16384 --batch 512 --cache-mib 6528 --draft-min 0.5 --profile agent
if errorlevel 1 pause
