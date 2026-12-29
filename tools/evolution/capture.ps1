param([string]$Root)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$runtime="$Root/editor"
if(Test-Path $runtime){throw 'Choose a new private capture directory'}
New-Item -ItemType Directory -Force $runtime | Out-Null
foreach($item in 'assets.tsv','EditorApp.exe','*.dll','D3D12','shaders','assets'){ Copy-Item "out/dev/src/editor/$item" -Destination $runtime -Recurse -Force }
New-Item -ItemType Directory -Force "$Root/material" | Out-Null
$hook=@"
        if(geology) if(auto path=std::getenv("ISOLITH_GEO_CAPTURE")) {
            static std::ofstream capture(path,std::ios::binary);
            static bool first=true;
            if(first) {
                unsigned n=unsigned(fieldSource.words.size());
                capture.write((const char*)&n,4);
                capture.write((const char*)fieldSource.words.data(),4*n);
                first=false;
            }
            capture.write((const char*)&frame,4);
            capture.write((const char*)&b.count,4);
            capture.write((const char*)b.jobs,jobBytes);
        }
"@
$line='        memcpy(f.jobs.map(),b.jobs,jobBytes);f.jobs.unmap();'
(Get-Content src/material/materialPass.h -Raw).Replace($line,"$hook`n$line") | Set-Content "$Root/material/materialPass.h"
Push-Location out/dev
try {
    $cmd=(ninja -t commands EditorDx12 | Where-Object {$_ -match 'cl.exe .*standardPasses.cpp$'}) -split ' +'
    $argsCl=$cmd[1..($cmd.Length-1)] | Where-Object {$_ -notmatch '^/(Zi|Zo|Fd|Fo|showIncludes)'}
    cl.exe "/I$Root" @argsCl "/Fo$Root/pass.obj"
    $rules=Get-Content build.ninja
    $i=($rules | Select-String 'EditorDx12.exe: CXX').LineNumber
    $obj=($rules[$i-1].Split('|')[0] -split ' +')[3..1000] | Where-Object {$_ -and $_ -notmatch 'standardPasses'}
    $libs=($rules[$i+3] -split ' +')[3..100]
    link.exe /nologo @obj "$Root/pass.obj" @libs /incremental:no /subsystem:windows /ENTRY:wmainCRTStartup /OPT:REF /OPT:ICF /manifest:embed "/manifestinput:$pwd/../../src/editor/ISOLITH.manifest" "/out:$runtime/EditorDx12.exe" "/implib:$Root/pass.lib"
} finally {Pop-Location}
