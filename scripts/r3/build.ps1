$ErrorActionPreference='Stop'
$vs=Get-ChildItem 'C:/Program Files*/Microsoft Visual Studio/*/*/Common7/Tools/Launch-VsDevShell.ps1' | Select-Object -Last 1
& $vs.FullName -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$dest='E:/Projects/AsymServe-assets'
cl.exe /nologo /LD /O2 /arch:AVX2 /fp:fast scripts/r3/features.c "/Fo$dest/features.obj" "/Fe$dest/features.dll"
if ($LASTEXITCODE) {throw 'cl failed'}
