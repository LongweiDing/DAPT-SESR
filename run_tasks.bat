@echo off
setlocal

set "PYTHON_EXE=D:\Anoconda\python.exe"
set "ENH_MODEL_NAME=Entire_LSUI"
set "ENH_TRAIN_DIR=path\to\enh_train_data"
set "ENH_VAL_DIR=path\to\enh_val_data"
set "ENH_TEST_DIR=path\to\enh_test_data"
set "ENH_SAVE_DIR=UIE/checkpoints"

set "ENH_SR_MODEL_NAME=UFO1202x_no_spatial_attention_tm"
set "ENH_SR_TRAIN_DIR=path\to\enh_sr_train_data"
set "ENH_SR_VAL_DIR=path\to\enh_sr_val_data"
set "ENH_SR_TEST_DIR=path\to\enh_sr_test_data"
set "ENH_SR_SAVE_DIR=SR/checkpoints"

if "%~1"=="" goto usage

set "TASK=%~1"
shift

if /I "%TASK%"=="enh_train" (
    "%PYTHON_EXE%" scripts\enh_train.py --train-dir "%ENH_TRAIN_DIR%" --val-dir "%ENH_VAL_DIR%" --save-dir "%ENH_SAVE_DIR%" --model-name "%ENH_MODEL_NAME%" %*
    goto end
)

if /I "%TASK%"=="enh_eval" (
    "%PYTHON_EXE%" scripts\enh_eval.py --mode eval --test-dir "%ENH_TEST_DIR%" --test-save-dir "%ENH_SAVE_DIR%" --model-name "%ENH_MODEL_NAME%" %*
    goto end
)

if /I "%TASK%"=="enh_sr_train" (
    "%PYTHON_EXE%" scripts\enh_sr_train.py --train-dir "%ENH_SR_TRAIN_DIR%" --val-dir "%ENH_SR_VAL_DIR%" --save-dir "%ENH_SR_SAVE_DIR%" --model-name "%ENH_SR_MODEL_NAME%" %*
    goto end
)

if /I "%TASK%"=="enh_sr_eval" (
    "%PYTHON_EXE%" scripts\enh_sr_eval.py --mode eval --test-dir "%ENH_SR_TEST_DIR%" --test-save-dir "%ENH_SR_SAVE_DIR%" --model-name "%ENH_SR_MODEL_NAME%" %*
    goto end
)

:usage
echo Usage:
echo   run_tasks.bat enh_train [extra args]
echo   run_tasks.bat enh_eval [extra args]
echo   run_tasks.bat enh_sr_train [extra args]
echo   run_tasks.bat enh_sr_eval [extra args]
echo.
echo Edit the default paths at the top of this file before first use.

:end
endlocal
