@echo off
rem Standing vs Walking - run the training pipeline in a visible window with progress bars.
rem   train.bat                 shows a menu
rem   train.bat motion video    runs the named steps: data, images, motion, video
setlocal EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
title Standing vs Walking - training

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Could not find the Python environment in .venv - see README.md for setup.
    pause
    exit /b 1
)
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set PYTHONWARNINGS=ignore
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
if not defined JAAD_NAME set JAAD_NAME=baseline

set "STEPS=%*"
if not "%STEPS%"=="" goto run

:menu
cls
echo.
echo   STANDING vs WALKING - training
echo   ===========================
echo.
echo   1  Build the dataset         about 5 min
echo   2  Train the image models    about 25 min
echo   3  Train the motion model    about 5 min
echo   4  Test on video clips       about 3 min
echo   5  Everything, 1 to 4        about 40 min
echo.
set "CHOICE="
set /p CHOICE=  Type a number and press Enter: 
if "%CHOICE%"=="1" set "STEPS=data"
if "%CHOICE%"=="2" set "STEPS=images"
if "%CHOICE%"=="3" set "STEPS=motion"
if "%CHOICE%"=="4" set "STEPS=video"
if "%CHOICE%"=="5" set "STEPS=data images motion video"
if "%STEPS%"=="" goto menu

:run
if not exist reports mkdir reports
> reports\last_run.txt echo STARTED %date% %time% steps: %STEPS%
set TOTAL=0
for %%S in (%STEPS%) do set /a TOTAL+=1
set N=0
set FAILED=0
set "T0=%time%"
for %%S in (%STEPS%) do (
    set /a N+=1
    call :step_%%S
    if errorlevel 1 (
        set FAILED=1
        goto finish
    )
)
goto finish

rem ------------------------------------------------------------------------------------------
:step_data
call :header "Build the dataset" "The pose model finds every person in the videos. We keep only clear full-body shots" "and crop them: 100 standing and 100 walking for training, plus the outside test images."
"%PY%" scripts\build_dataset.py
goto step_done

:step_jaad
call :header "Build the JAAD dataset" "From 346 street videos: 100 standing and 100 walking images, each from a different person," "plus a large test set from separate videos the model never trains on."
"%PY%" scripts\build_jaad.py
goto step_done

:step_compare
call :header "Compare training data" "The same models trained on KTH, on JAAD and on a mix, always about 100 images per class," "then tested on 422 JAAD test images and the 90 Commons images they never saw."
"%PY%" scripts\compare_data.py
goto step_done

:step_jaadval
call :header "Video test on JAAD validation videos" "The full video system - tracking, leg movement, smoothing - is scored against human labels" "on every frame of the 32 JAAD validation videos. Used for improving; the test videos stay untouched."
"%PY%" scripts\eval_jaad_video.py --split val --name %JAAD_NAME% %JAAD_ARGS%
goto step_done

:step_tune
call :header "Choose when to trust leg movement" "People are found once in the 29 JAAD validation videos, then 10 rules are tried on exactly" "the same detections. The best rule on validation is saved. Test videos are not used."
"%PY%" scripts\tune_fusion.py
goto step_done

:step_trackval
call :header "Build JAAD tracklets - validation videos" "Every tracked person is cut into 2-second pieces with the human label," "and rhythm, leg and movement features are measured for each piece."
"%PY%" scripts\build_tracklets.py --split val
goto step_done

:step_tracktrain
call :header "Build JAAD tracklets - training videos" "Same as above for the 188 training videos. People are found and tracked once and saved," "so later experiments reuse them. This is the longest step, about 30-40 minutes."
"%PY%" scripts\build_tracklets.py --split train
goto step_done

:step_ablate
call :header "Which motion features help? (ablation)" "The same model is trained with different feature groups and scored with 5-fold" "cross-validation grouped by video, on JAAD training and validation videos only."
"%PY%" scripts\ablate_features.py
goto step_done

:step_tune2
call :header "Compare motion judges in the full video system" "The old 1-second judge and the new 2-second judges (legs, legs + upper-body bob) are tried" "with both fusion rules on the same saved detections of the validation videos."
"%PY%" scripts\tune_video2.py
goto step_done

:step_fusion
call :header "Learned fusion (out-of-fold)" "Both judges are retrained 5 times, each time without one group of training videos, and the" "fusion model learns only from their answers on videos they never saw. Then validation."
"%PY%" scripts\fusion_oof.py
goto step_done

:step_select
call :header "Choose video settings fairly (out-of-fold, same frames)" "All options - photo only, motion judges, equal vote, learned fusion - are scored on the same" "frames of 188 training videos, with judges that never saw those videos. 5 photo-judge draws."
"%PY%" scripts\select_oof.py
goto step_done

:step_test
call :header "THE ONE-TIME JAAD TEST RUN (pre-registered)" "People are found in the 126 test videos once, then labelled with the locked judges." "This can run only once; see docs/PREREGISTRATION.md."
"%PY%" scripts\test_once.py
goto step_done

:step_pie
call :header "Build PIE tracklets (training sets only; set03 is refused)" "People are found and tracked around every labelled PIE pedestrian, then cut into 2-second" "windows with the same features as JAAD. Progress is saved after every video."
"%PY%" scripts\pie_tracklets.py
goto step_done

:step_selectpie
call :header "Phase 2 selection on JAAD and PIE (out-of-fold)" "Motion judges with and without PIE standers are compared on JAAD training videos and on" "PIE sets 01, 02, 05 (one set held out at a time). PIE set03 stays untouched."
"%PY%" scripts\select_oof_pie.py
goto step_done

:step_pietest
call :header "THE ONE-TIME PIE set03 TEST (pre-registered)" "Checks all 19 clips and every model hash, then finds people around labelled frames and scores" "the locked systems once. See docs/PREREGISTRATION_PIE.md."
"%PY%" scripts\test_pie.py
goto step_done

:step_images
call :header "Train the image models" "Six models learn Standing vs Walking from single photos. Each is tested on people it never saw" "- 5 rounds, the home test - and then on brand-new footage, the outside test."
"%PY%" scripts\train_eval.py
goto step_done

:step_motion
call :header "Train the motion model" "Instead of one photo, this model watches about 1 second of each person's legs." "Walking legs swing open and closed; standing legs stay still."
"%PY%" scripts\train_motion.py
goto step_done

:step_video
call :header "Test on video clips" "The full video pipeline runs on 7 clips it never trained on. We compare: one frame only," "motion only, both combined, and the final smoothed label that the demo shows."
"%PY%" scripts\eval_video.py
goto step_done

:header
set "CUR=%~1"
echo.
echo ==========================================================================================
echo   STEP %N% of %TOTAL%: %~1
echo   %~2
echo   %~3
echo   Started at %time%
echo ==========================================================================================
>> reports\last_run.txt echo RUNNING %~1 %time%
exit /b 0

:step_done
set RC=%errorlevel%
if "%RC%"=="0" (
    >> reports\last_run.txt echo OK %CUR% %time%
    echo.
    echo   Finished: %CUR% at %time%
) else (
    >> reports\last_run.txt echo FAILED %CUR% exit code %RC% %time%
    echo.
    echo   *** FAILED: %CUR% - exit code %RC%. Scroll up to see the error. ***
)
exit /b %RC%

rem ------------------------------------------------------------------------------------------
:finish
echo.
echo ==========================================================================================
echo   RESULTS   started %T0%, ended %time%
echo ==========================================================================================
if exist reports\results.md (
    echo.
    echo   Image models - accuracy on unseen KTH people, and on new footage:
    echo.
    type reports\results.md
)
if exist reports\video_results.md (
    echo.
    echo   Video pipeline - share of correct frames per clip:
    echo.
    type reports\video_results.md
)
>> reports\last_run.txt echo DONE failed=%FAILED% %time%
echo.
if "%FAILED%"=="1" (echo   One step failed - see the messages above.) else (echo   All steps finished.)
echo.
echo   This window closes by itself in 2 minutes. Press any key to close it now.
timeout /t 120 >nul
endlocal
