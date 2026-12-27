$ErrorActionPreference='Stop'
$vs=Get-ChildItem 'C:/Program Files*/Microsoft Visual Studio/*/*/Common7/Tools/Launch-VsDevShell.ps1' | Select-Object -Last 1
& $vs.FullName -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$dest='E:/Projects/AsymServe-assets'
cl.exe /nologo /LD /O2 /arch:AVX2 /fp:fast scripts/r36/features.c "/Fo$dest/features16.obj" "/Fe$dest/features16.dll"
if ($LASTEXITCODE) {throw 'cl failed'}
