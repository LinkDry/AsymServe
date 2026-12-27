$ErrorActionPreference='Stop'
$vs=Get-ChildItem 'C:/Program Files*/Microsoft Visual Studio/*/*/Common7/Tools/Launch-VsDevShell.ps1' | Select-Object -Last 1
& $vs.FullName -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$dest='E:/Projects/AsymServe-assets/trace4'
cl.exe /nologo /std:c++17 /EHsc /LD /O2 "/I$env:CUDA_PATH/include" scripts/r4/load.cpp "/Fo$dest/load.obj" "/Fe$dest/load.dll" /link "/LIBPATH:$env:CUDA_PATH/lib/x64" cublas.lib cudart.lib
if ($LASTEXITCODE) {throw 'cl failed'}
