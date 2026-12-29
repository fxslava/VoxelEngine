# Build one private instrumented DX12 editor by substituting the pass object,
# following tools/evolution/capture.ps1. Run in an x64 MSVC slot build block.
param([Parameter(Mandatory)][string]$Root)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$Root=[IO.Path]::GetFullPath($Root,$pwd.Path)
New-Item -ItemType Directory "$Root/material" | Out-Null
$code=Get-Content src/material/materialPass.h -Raw
function Add-Probe([string]$Marker,[string]$Replacement){
    if($script:code.Split([string[]]@($Marker),[System.StringSplitOptions]::None).Count -ne 2){
        throw "Unexpected source context $Marker"
    }
    $script:code=$script:code.Replace($Marker,$Replacement)
}
# Retain the normal public recipe validation. In this diagnostic executable only,
# the unrestricted setting resolves to a literal 65536 before planning.
Add-Probe 'budget=s.geoBatch?U(s.geoBatch):atlas.decoded.capacity();' 'budget=s.geoBatch?U(s.geoBatch):65536u;'
Add-Probe 'std::ofstream trace,oracle;' @'
std::ofstream trace,oracle,telemetry;
    std::vector<Key> probeKeys;
    uint64_t probeRead=0;
    U probeDemand=0;
'@
Add-Probe 'trace.open(p);' @'
trace.open(p);
            telemetry.open(std::string(p)+".keys",std::ios::binary);
            if(!telemetry) throw std::runtime_error("Cannot open streaming probe");
'@
Add-Probe 'const bool current=gpuDriven?(finish(f),false):readDemand(f,light);' @'
const auto probeStart=Clock::now();
        const bool current=gpuDriven?(finish(f),false):readDemand(f,light);
        probeRead=microsSince(probeStart);
        probeDemand=U(demand.size());
'@
Add-Probe '            generate(cmd,target,slot,batch);' @'
            const auto beforeGenerate=Clock::now();
            generate(cmd,target,slot,batch);
            const auto beforePublish=Clock::now();
'@
Add-Probe '            if(wave6::settings.geology) repairDetails(cmd,target);' @'
            const auto beforeDetail=Clock::now();
            if(wave6::settings.geology) repairDetails(cmd,target);
            const auto afterDetail=Clock::now();
            if(telemetry.is_open()){
                auto us=[](auto a,auto b){return U(std::chrono::duration_cast<std::chrono::microseconds>(b-a).count());};
                U header[]={target.row.frame,batch.count,probeDemand,U(probeRead),
                    us(beforeGenerate,beforePublish),us(beforePublish,beforeDetail),us(beforeDetail,afterDetail)};
                static_assert(sizeof(Key)==16);
                probeKeys.resize(batch.count);
                for(U i=0;i<batch.count;++i) probeKeys[i]=batch.jobs[i].key;
                telemetry.write(reinterpret_cast<const char*>(header),sizeof(header));
                if(batch.count) telemetry.write(reinterpret_cast<const char*>(probeKeys.data()),batch.count*sizeof(Key));
                if(!telemetry) throw std::runtime_error("Streaming probe write failed");
            }
'@
Set-Content "$Root/material/materialPass.h" -Value $code -Encoding utf8
Push-Location out/dev
try {
    $cmd=(ninja -t commands EditorDx12 | Where-Object {$_ -match 'cl.exe .*standardPasses.cpp$'}) -split ' +'
    $argsCl=$cmd[1..($cmd.Length-1)] | Where-Object {$_ -notmatch '^/(Zi|Zo|Fd|Fo|showIncludes)'}
    cl.exe "/I$Root" @argsCl "/Fo$Root/pass.obj"
    $rules=Get-Content build.ninja
    $i=($rules | Select-String 'EditorDx12.exe: CXX').LineNumber
    $obj=($rules[$i-1].Split('|')[0] -split ' +')[3..1000] | Where-Object {$_ -and $_ -notmatch 'standardPasses'}
    $libs=($rules[$i+3] -split ' +')[3..100]
    link.exe /nologo @obj "$Root/pass.obj" @libs /incremental:no /subsystem:windows /ENTRY:wmainCRTStartup /OPT:REF /OPT:ICF /manifest:embed "/manifestinput:$pwd/../../src/editor/ISOLITH.manifest" "/out:$Root/EditorDx12.exe" "/implib:$Root/probe.lib"
} finally {Pop-Location}
