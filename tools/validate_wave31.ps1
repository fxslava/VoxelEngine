[CmdletBinding()]
param(
    [string]$Build = 'out/build/wave3',
    [string]$Results = ('out/wave31-' + (Get-Date -Format 'yyyyMMdd-HHmmss')),
    [int]$Frames = 300
)
$ErrorActionPreference = 'Stop'
if ($Frames -lt 240) { throw 'At least 240 frames are needed to exercise all phases.' }
$exe = (Resolve-Path "$Build/src/editor/EditorApp.exe").Path
$folder = (New-Item -ItemType Directory -Path $Results).FullName
$saved = Join-Path $folder 'reopened.scene'
$foundry = (Resolve-Path 'assets/scenes/Foundry.scene').Path

# The scripted Foundry dabs all land in one fine page. For each voxel the
# blend is monotone. Evaluating both possible extrema bounds the answer for
# every input field, including samples inside the baked procedural layer.
if (-not ('FoundryJournal' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.IO;
public static class FoundryJournal {
    private static int Apply(int v, int i) {
        double x = (i % 32)*0.5, y = 16+(i/1024)*0.5, z = (i/32%32)*0.5;
        for (int f=12; f<164; f+=4) {
            double dx = x - (5+f/4%6), dy = y-26, dz = z-6;
            double d = Math.Sqrt(dx*dx+dy*dy+dz*dz)-2.5;
            if (d>1) continue;
            int target = (f&4)!=0
                ? Math.Min(v,Math.Max(0,(int)(127.5+127*d)))
                : Math.Max(v,Math.Min(255,(int)(127.5-127*d)));
            v = (v+3*target+2)/4;
        }
        return v;
    }
    public static void Check(string path) {
        byte[][] pages = new byte[11][];
        using (var r = new BinaryReader(File.OpenRead(path))) {
            if (r.ReadUInt32()!=0x32445856) throw new Exception("Missing grid header");
            r.BaseStream.Position=40;
            while (r.BaseStream.Position < r.BaseStream.Length) {
                if (r.ReadUInt32()!=0x31445856) throw new Exception("Invalid journal record");
                int count=r.ReadInt32();
                if (count<=0 || count>11 || r.ReadInt64()!=38) throw new Exception("Stale journal revision");
                for (int j=0;j<count;++j) {
                    int l=r.ReadInt32();
                    if (l<0 || l>=11 || pages[l]!=null || r.ReadInt32()!=(32>>l) ||
                        r.ReadInt32()!=(5>>l) || r.ReadInt32()!=(32>>l)) throw new Exception("Wrong edit key");
                    r.ReadUInt64();
                    pages[l]=r.ReadBytes(32768);
                }
                if (r.ReadUInt64()!=(0x3174696d6d6f4356UL ^ 38UL)) throw new Exception("Uncommitted journal");
            }
        }
        int exact=0;
        for (int i=0;i<32768;++i) {
            int low=Apply(0,i), high=Apply(255,i);
            if (low==high) ++exact;
            if (pages[0][i]<low || pages[0][i]>high) throw new Exception("Incorrect fine density at "+i);
        }
        if (exact!=1035) throw new Exception("Unexpected brush footprint");
        for (int l=0;l<10;++l) {
            int offset=16*(((32>>l)&1)*33+((5>>l)&1)*1024);
            for (int i=0;i<4096;++i) {
                int a=(i%16)+(i/16%16)*32+(i/256)*1024, sum=0;
                for (int k=0;k<8;++k)
                    sum+=pages[l][2*a+(k&1)+((k>>1)&1)*32+(k>>2)*1024];
                if (pages[l+1][offset+a]!=(sum+4)/8) throw new Exception("Incorrect parent at LOD "+(l+1));
            }
        }
    }
}
'@
}

function Invoke-Wave31Route {
    param([string]$Name,[string]$Scene,[string]$Options)
    $log = Join-Path $folder "$Name.log"
    $err = Join-Path $folder "$Name.err"
    $captures = Join-Path $folder $Name
    $argsText = "--backend dx12 --scene ""$Scene"" --debug-layer --headless-size 960 540 --exit-after-frame $Frames --capture-dir ""$captures"" $Options"
    $started = Get-Date
    $process = Start-Process -FilePath $exe -ArgumentList $argsText -WindowStyle Hidden -PassThru -Wait -RedirectStandardOutput $log -RedirectStandardError $err
    if ($process.ExitCode -ne 0) { throw "$Name failed. Inspect $log and $err." }
    # GUI subsystem builds may emit only the engine log. Require this run's file.
    if (!(Get-Item -LiteralPath $log).Length -and (Test-Path logs/engine.log) -and
        (Get-Item logs/engine.log).LastWriteTime -ge $started) {
        Copy-Item -LiteralPath logs/engine.log -Destination $log
    }
    $lines = Get-Content -LiteralPath $log
    if ($lines -match 'broken chains [1-9]|overflow [1-9]|uncovered [1-9]|ERROR|failed to') {
        throw "$Name has a coverage, storage or GPU error. Inspect $log."
    }
    if (!($lines -match 'finished with status 0') -or !(Test-Path -LiteralPath "$captures/frame-$Frames.png")) {
        throw "$Name did not publish the final frame."
    }
    if ($Name -eq 'concurrent') {
        if (!($lines -match 'Published layer') -or !($lines -match 'disk [1-9]') -or !($lines -match '--save-scene: wrote')) {
            throw 'The exercise did not publish both kinds of content.'
        }
        $sceneJson = Get-Content -LiteralPath $saved -Raw | ConvertFrom-Json
        $files = $sceneJson.voxelSnapshot.files.PSObject.Properties.Name
        if ($sceneJson.voxelSnapshot.revision -ne 38) { throw 'Expected all 38 committed brush transactions.' }
        if (!($files -contains 'edits.vxd') -or !($files -match '\.voxel$')) {
            throw 'The snapshot is missing edited density or a voxelized layer.'
        }
        [FoundryJournal]::Check("$folder/reopened.layers/$($sceneJson.voxelSnapshot.id)/edits.vxd")
        Write-Host "Brush bounds, 1035 exact fine samples and 40960 filtered parent samples passed."
    }
    $stats = ($lines -match '\[DX12\] \d+ frames' | Select-Object -Last 1)
    if (!$stats) { throw "Missing $Name frame-time telemetry." }
    $last = $lines -match "GPU $Frames \|" | Select-Object -Last 1
    $report = [PSCustomObject]@{ Run=$Name; Timing=$stats; LastFrame=$last }
    $report | Format-List
    $report | ConvertTo-Json -Compress | Add-Content -LiteralPath "$folder/summary.jsonl"
}

Invoke-Wave31Route control $foundry ''
Invoke-Wave31Route concurrent $foundry "--exercise-authoring --voxelize-layer 100 --voxelize-after 18 --save-scene ""$saved"" --save-after 210"
Invoke-Wave31Route reload $saved ''
$a = (Get-FileHash "$folder/concurrent/frame-$Frames.png").Hash
$b = (Get-FileHash "$folder/reload/frame-$Frames.png").Hash
if ($a -ne $b) { throw 'Final rendered snapshot differs after reload.' }
Write-Host "Final PNG matches after reload ($a)"
Write-Host "Release evidence saved under $folder"
