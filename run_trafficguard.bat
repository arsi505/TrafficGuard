@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHON_EXE=%PROJECT_ROOT%.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo TrafficGuard virtual environment missing: "%PYTHON_EXE%"
  exit /b 1
)
cd /d "%PROJECT_ROOT%"
if "%TRAFFICGUARD_PORT%"=="" (
  for /f %%P in ('"%PYTHON_EXE%" -c "import socket; p=8501
while p < 8600:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(('127.0.0.1', p))
        print(p)
        break
    except OSError:
        p += 1
    finally:
        s.close()"') do set "TRAFFICGUARD_PORT=%%P"
)
if "%TRAFFICGUARD_PORT%"=="" (
  echo No available localhost port found in range 8501-8599. Set TRAFFICGUARD_PORT manually.
  exit /b 1
)
echo Starting TrafficGuard at http://127.0.0.1:%TRAFFICGUARD_PORT%
"%PYTHON_EXE%" -m streamlit run "%PROJECT_ROOT%dashboard\app.py" --server.address 127.0.0.1 --server.port %TRAFFICGUARD_PORT% --server.headless true
endlocal
