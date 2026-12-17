@echo off
setlocal
set "source=%~f1"
pushd "%~dp0..\.." || exit /b 1
if not defined source set "source=part2\part2_mpi.cpp"

set "mpiDir=%LOCALAPPDATA%\Temp\supercomp-intel-mpi-2021.19.2"
set "sdk=%mpiDir%\impi-devel\impi_devel-2021.19.2.data\data\Library"
set "I_MPI_ROOT=%mpiDir%\impi-rt\impi_rt-2021.19.2.data\data\Library"
set "I_MPI_FABRICS=shm"
set "PATH=%I_MPI_ROOT%\bin;C:\msys64\ucrt64\bin;%PATH%"
set "out=.build\self-check"
if not exist "%out%\" mkdir "%out%" || goto :failed

echo Building "%source%"
g++ -std=c++11 -O2 -DMPICH_SKIP_MPICXX -isystem "%sdk%\include" "%source%" "%I_MPI_ROOT%\bin\impi.dll" -o "%out%\part2_mpi.exe" || goto :failed
for %%p in (1 2 4) do (
    echo Running with %%p MPI processes
    "%I_MPI_ROOT%\bin\mpiexec.exe" -localonly -n %%p "%out%\part2_mpi.exe" 80 80 1e-8 "%out%\mpi-p%%p.dat" > "%out%\mpi-p%%p.log" || goto :failed
    python part2\tests\check_solution.py results\reference-80x80\seq-80-80 "%out%\mpi-p%%p" %%p || goto :failed
)
popd
exit /b 0

:failed
popd
exit /b 1
