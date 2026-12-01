@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1
"%~dp0.venv\Scripts\python.exe" run_experiments.py %*
set "task_exit=%errorlevel%"
popd
exit /b %task_exit%
