@echo off
rem Double-click: the paper's final run. All four methods (MSM, MSMP, MSMP+, wMSMP+) on seeds 100-109 with the
rem full MSM grid, then the figures (results\full_run_figs.png, results\full_run_table.csv) and the paper figures
rem (..\figures\*.pdf, next to main.tex). Earlier results are moved to results\archive\ first, so the run starts
rem fresh (otherwise finished jobs would be reused). Roughly 1-2 hours on 8 cores (python run_full.py --estimate projects it). Log: results\run_final_log.txt
cd /d "%~dp0"
set PY=python
%PY% --version >nul 2>&1 || set PY=py
if not exist results mkdir results
if exist results\full_run (
  if not exist results\archive mkdir results\archive
  move results\full_run results\archive\full_run >nul
  if exist results\full_run.csv move results\full_run.csv results\archive\ >nul
  if exist results\full_run_table.csv move results\full_run_table.csv results\archive\ >nul
  if exist results\full_run_figs.png move results\full_run_figs.png results\archive\ >nul
)
echo Started %date% %time% > results\run_final_log.txt
echo Running the final run (about 1-2 hours). Keep the laptop plugged in and the lid open.
%PY% -u run_full.py --methods msm msmp+ idf msmp >> results\run_final_log.txt 2>&1
%PY% -u run_full.py --plot >> results\run_final_log.txt 2>&1
%PY% -u scripts\plot_paper_figs.py >> results\run_final_log.txt 2>&1
echo Finished %date% %time% >> results\run_final_log.txt
type results\run_final_log.txt
pause
