# Generate a deterministic editor-thread job for the editable SplineGallery scene.
param([Parameter(Mandatory)][string]$Destination,[ValidateRange(1,100)][int]$Cycles=10)
$ErrorActionPreference='Stop'
$commands = @(
    @{op='capture'; label='before'; atFrame=60}
    for($i=0;$i -lt $Cycles;$i++){
        # Cross page boundaries and periodically collapse a span to zero length.
        foreach($x in -48,-20,0,20,48,20,0,-20){
            @{op='splinePoint'; name='Switchback'; index=1
              position=@($x,0,$(if($x -eq 0){0}else{42}))
              closed=($x -gt 0); tangent=@($x,3,14); radius=(8+$i%3)}
        }
        @{op='splinePoint'; name='Aqueduct'; index=1; width=(18+$i%6); height=(19+$i%3); roll=(24-5*$i)}
        @{op='transform'; name='Clear opening'; scale=@((0.6+0.1*($i%5)),0.9,1)}
        foreach($op in 'sceneUndo','sceneUndo','sceneRedo','sceneRedo'){ @{op=$op} }
    }
    @{op='capture'; label='after'}
)
$commands | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $Destination -Encoding utf8
