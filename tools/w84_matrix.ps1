#requires -Version 7.3
param([Parameter(Mandatory)][string]$Slot,[Parameter(Mandatory)][string]$Session,
      [Parameter(Mandatory)][ValidateSet('Controls','Experiments','Reference','Review','Final','Repeat','Latency','Room','Untraced','Isolated','Pacing','Factors','Settling','Convergence')]
      [string[]]$Phase)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$id=@{Slot=$Slot;Session=$Session}
$bench="$PSScriptRoot/w84_bench.ps1"
$opt=@{CULL=7;PROBE_LOOKUP=1;CAPTURE_REUSE=3;W6_COALESCE=1;W6_FILTER=1;NEAR_FIRST=1}
$visual=@{Trace='full';Shots=$true;Cases=@('Still','Entrance','Height','Build','Sun','Turn','CaveFlight','Flight','Return','Empty')}
$high=@{Profile='Cinematic';Trace='full';Shots=$true;Cases=@('Still','Entrance')}
foreach($step in $Phase) {
    switch($step) {
        Controls {
            & $bench @id -Side Census -Cases Still,Height,Entrance -Trace full
            & $bench @id -Side CineCensus -Cases Still -Trace full -Profile Cinematic
            & $bench @id -Side Base
            & $bench @id -Side CineBase -Profile Cinematic
            & $bench @id -Side Control -Cases Height,Still,Entrance,Build
            & $bench @id -Side CineControl -Cases Height,Build -Profile Cinematic
        }
        Experiments {
            & $bench @id -Side Camera -Cases Height -Options @{CULL=1}
            & $bench @id -Side SunCull -Cases Height -Options @{CULL=2}
            & $bench @id -Side GICull -Cases Height -Options @{CULL=4}
            & $bench @id -Side Lookup -Cases Height -Options @{PROBE_LOOKUP=1}
            & $bench @id -Side Order -Cases Height -Options @{NEAR_FIRST=1}
            & $bench @id -Side Reuse -Cases Still -Options @{CAPTURE_REUSE=3}
            & $bench @id -Side W6Tags -Cases Entrance -Options @{W6_COALESCE=1}
            & $bench @id -Side W6Filter -Cases Entrance -Options @{W6_FILTER=1}
            & $bench @id -Side Combined -Cases Height,Still -Options @{CULL=7;PROBE_LOOKUP=1;CAPTURE_REUSE=3;NEAR_FIRST=1}
            & $bench @id -Side MediaAudit -Cases Media -Profile Cinematic
        }
        Reference {
            & $bench @id -Side RefImages -Cases HeightControl,BuildControl -Trace full
            & $bench @id -Side RefImages @visual
            & $bench @id -Side CineRef @high
        }
        Review {
            & $bench @id -Side FinalImages @visual -Options $opt
            & $bench @id -Side CineReview @high -Options $opt
        }
        Final {
            & $bench @id -Side Fixed -Cases Height
            & $bench @id -Side Final -Options $opt -Cases Height,Still,Flight,Turn,Return,Entrance,CaveFlight,Build
            & $bench @id -Side CineFixed -Cases Height -Profile Cinematic
            & $bench @id -Side CineFinal -Profile Cinematic -Options $opt -Cases Height,Still,Flight,Turn,Return,Entrance,CaveFlight,Build
        }
        Repeat {
            & $bench @id -Side Repeat -Cases Still,Height -Options $opt
            & $bench @id -Side RepeatBase -Cases Height,Still
        }
        Convergence {
            & $bench @id -Side FinalImages -Cases Convergence -Trace full -Shots -Options $opt
            & $bench @id -Side RefImages -Cases Convergence -Trace full -Shots
        }
        Settling {
            & $bench @id -Side RefImages -Cases Settling -Trace full -Shots
            & $bench @id -Side FinalImages -Cases Settling -Trace full -Shots -Options $opt
        }
        Room {
            & $bench @id -Side RefImages -Cases Room -Trace full -Shots
            & $bench @id -Side FinalImages -Cases Room -Trace full -Shots -Options $opt
        }
        Isolated {
            # Fresh controls with external activity sampled on the same executable.
            & $bench @id -Side Isolated -Cases Flight,Turn,Return,Entrance,CaveFlight,Build
            & $bench @id -Side CineIsolated -Cases Still,Flight,Turn,Return,Entrance,CaveFlight,Build -Profile Cinematic
        }
        Factors {
            & $bench @id -Side FixedCamera -Cases Height -Options @{CULL=1}
            & $bench @id -Side FixedSun -Cases Height -Options @{CULL=2}
            & $bench @id -Side FixedGI -Cases Height -Options @{CULL=4}
            & $bench @id -Side FixedLookup -Cases Height -Options @{PROBE_LOOKUP=1}
            & $bench @id -Side FixedOrder -Cases Height -Options @{NEAR_FIRST=1}
            & $bench @id -Side FixedReuse -Cases Still -Options @{CAPTURE_REUSE=3}
            & $bench @id -Side FixedTags -Cases Entrance -Options @{W6_COALESCE=1}
            & $bench @id -Side FixedFilter -Cases Entrance -Options @{W6_FILTER=1}
        }
        Pacing {
            & $bench @id -Side FlyBase -Cases Flight
            & $bench @id -Side FlyRepeat -Cases Flight -Options $opt
            & $bench @id -Side Present -Cases Height,Still -Options $opt
            $tearing=$opt.Clone()
            $tearing.TEARING=1
            & $bench @id -Side Tearing -Cases Still,Height -Options $tearing
        }
        Untraced {
            & $bench @id -Side NoTraceBase -Cases Height -Trace off
            & $bench @id -Side NoTrace -Cases Height -Trace off -Options $opt
        }
        Latency {
            & $bench @id -Side Response -Cases Height,Build -Trace full
            & $bench @id -Side Latency -Cases Height,Build -Trace full -Options $opt
        }
    }
}
