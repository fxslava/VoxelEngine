# Editor commands and keyboard shortcuts

Both EditorCuda and EditorDx12 compile the same input sources listed in
`src/editor/editorSources.cmake`. Edit > Editor Settings > Keyboard Shortcuts
opens the profile editor. The default shortcut is Ctrl+Comma. Search by
display name, semantic ID, context or chord. The binding itself opens capture.
Press a key or click or scroll inside the capture box. Apply commits a change
immediately. A collision in the same context requires explicit reassignment.
Reset restores one command and Restore defaults restores the whole keymap.

## Dispatch

1. EditorApp supplies the active tool and authoring availability. EditorUI
   adds focus, hover, selection, editing and play state after drawing the
   viewport and panels.
2. EditorInputManager samples ImGui once for command dispatch. A test can
   also supply an InputFrame directly. Mouse commands require the viewport
   image. The move ID ImGui assigns to a blank-image drag is exempt from
   widget capture only inside the focused viewport.
3. ContextResolver excludes text input, active widgets, popups, gizmos and
   navigation. A modal operation exclusively owns confirmation and cancellation.
   Otherwise priority descends through the active tool, Sculpt, viewport or
   outliner, scene, then global editor. An unavailable specific command
   keeps a less specific command from firing accidentally.
4. EditorShortcuts invokes the winning handler. Built-in handlers queue
   semantic actions for same-frame consumption by the UI, application or
   terrain panel. Held interactions track the original physical key. Input
   loss withdraws a stroke or modal preview and clears held state. The camera
   receives the wheel only when the editor has left it unclaimed.

F frames a selection outside Sculpt. In the sculpt viewport F adjusts
radius, Shift+F adjusts strength and Ctrl+F adjusts hardness. Move horizontally
and hold Shift for one tenth sensitivity. Radius doubles every 96 pixels.
LMB or Enter confirms, RMB or Escape restores the original value. A
confirmation click cannot start a stroke. Outside modal adjustment RMB
and MMB retain camera look and pan. Escape cancels a stroke in Sculpt and
clears a scene selection elsewhere. The outliner owns F2 for rename.
Ctrl+Y remains a second Redo binding alongside Ctrl+Shift+Z.

The original eight slots in each representation keep IDs
`Sculpt.SelectBrush.1` through `Sculpt.SelectBrush.8`. Press 9 for
`Sculpt.ClayBuild` from either bank. This command activates the voxel
representation. Comma and period cycle through nine brushes in Voxel and
eight in Heightfield. Ctrl+LMB and Alt+LMB both invoke `Sculpt.Invert`
on a fresh profile. An existing explicit binding list is preserved.
Alt+LMB is available only for inversion. Camera navigation and UI capture
take priority. Changing modifiers during a drag affects the next sample.

N toggles between live and frozen alignment. Shift+N cycles Hit, Averaged
and Live. [Clay and masks](15-clay-and-masks.md) describes the projection
frame and the separate brush profile.

## Extending the registry

Register commands at startup before loading the profile. Supply a permanent
ID, display name, category, context, interaction, default chords, availability
predicate and handler. A tool command also names the active tool. External
handlers can use the callback directly without adding a built-in action.
Continuous commands repeat while held. Release commands fire on key-up.
Temporary overrides and modal commands can provide a finish callback for
commit or rollback. Modal commands can also provide a movement callback.
Register outside dispatch and keep callback targets alive for the session.

## Profile format

The active file is `%APPDATA%/ISOLITH/keymap.json`. Both editors load it
at startup and use the same schema for import and export. Changes apply
in the editor performing them. An already-running second process reads
the new file on its next startup or import.

```json
{
  "version": 1,
  "bindings": {
    "Editor.Redo": ["Ctrl+Shift+Z", "Ctrl+Y"],
    "Sculpt.AdjustRadius": ["F"],
    "Sculpt.WheelRadius": ["Ctrl+Wheel"],
    "Sculpt.TemporarySmooth": ["Shift+LMB"]
  }
}
```

An explicit empty array clears a binding. Missing IDs inherit new defaults
after explicit bindings have claimed their chords. Unknown IDs are ignored.
Import validates the complete mapping before applying it. Unsupported versions,
duplicate fields, ambiguous bindings and loss of the last confirm or cancel
gesture leave the live mapping intact. Saving flushes a sibling temporary
file before replacing the destination. A failed write is reported in Settings.

## Verification

Build EditorShortcutTests in each configuration and run CTest with
`-R ^EditorShortcuts$`. The tests include a real ImGui capture dialog,
focus loss during a viewport drag, modal rollback and profile migration.
The existing palette smoke test runs with
`./tools/test_wave5_sculpt_ui.ps1 -Build out/native`.

Run the GPU checks under the workspace benchmark lease. Supply a local
Canyon.scene with its Canyon.layers sibling and a fresh output directory.

```powershell
python -B tools/test_editor_shortcuts.py --dx12 out/native/src/editor/EditorDx12.exe --cuda out/dual/src/editor/EditorCuda.exe --canyon ../fixture/Canyon.scene --out ../canyon-results
```

The interactive case feeds the editor's ImGui event queue with navigation
and normal window rendering enabled. It checks brush selection, the numerical
results of adjustment and rollback, temporary overrides and cancellation.
The other cases check 110 stationary Heightfield and 110 moving Voxel input
frames per backend against the preview log, then require release and commit.
These are input and dispatch tests. They do not measure mesh convergence.
