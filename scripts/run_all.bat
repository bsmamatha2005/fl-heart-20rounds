@echo off
rem Runs FedAvg, FedProx and FedCurv for N rounds. Usage: scripts\run_all.bat 20
rem Run it from any folder with the venv active. Results go to <project>\artifacts
setlocal
set ROUNDS=%1
if "%ROUNDS%"=="" set ROUNDS=20
pushd "%~dp0.."
set HEARTFL_HOME=%CD%
echo === FedAvg, %ROUNDS% rounds ===
call flwr run . local --stream --run-config "num-server-rounds=%ROUNDS%"
echo === FedProx, %ROUNDS% rounds ===
call flwr run . local --stream --run-config "num-server-rounds=%ROUNDS% proximal-mu=0.1"
echo === FedCurv, %ROUNDS% rounds ===
call flwr run . local --stream --run-config "num-server-rounds=%ROUNDS% curv-lambda=1.0"
popd
echo.
echo Done. Check the artifacts folder for fedavg_r%ROUNDS%, fedprox_r%ROUNDS% and fedcurv_r%ROUNDS% files.