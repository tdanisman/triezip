@echo off
rem Builds bin\zmknn.exe, bin\ncdknn.exe and bin\vpknn.exe with MSVC (x64, OpenMP).
rem ncdknn loads bin\zlib1.dll at run time; headers are in third_party\zlib.
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if not exist "%~dp0bin" mkdir "%~dp0bin"
cl /nologo /O2 /openmp /EHsc /std:c++17 /W3 /D_CRT_SECURE_NO_WARNINGS "%~dp0src\zmknn.cpp" /Fe"%~dp0bin\zmknn.exe" /Fo"%~dp0bin\\" || exit /b 1
cl /nologo /O2 /openmp /EHsc /std:c++17 /W3 /D_CRT_SECURE_NO_WARNINGS /I"%~dp0third_party\zlib" "%~dp0src\ncdknn.cpp" /Fe"%~dp0bin\ncdknn.exe" /Fo"%~dp0bin\\" || exit /b 1
cl /nologo /O2 /openmp /EHsc /std:c++17 /W3 /D_CRT_SECURE_NO_WARNINGS /I"%~dp0third_party\zlib" "%~dp0src\vpknn.cpp" /Fe"%~dp0bin\vpknn.exe" /Fo"%~dp0bin\\" || exit /b 1
endlocal
