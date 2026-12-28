; Compile only against the fresh staging tree built by Build-Installer.ps1.
#if VER < EncodeVer(6, 3) || VER >= EncodeVer(8, 0)
  #error Inno Setup 6.3 or later in the 6.x or 7.x series is required.
#endif

#define Product "ISOLITH Editor"
#define ProductId "ISOLITH.Editor"
#define Editor "EditorApp.exe"
#define Startup "--backend auto --scene assets/scenes/Foundry.scene"

[Setup]
AppId={#ProductId}
AppName={#Product}
AppVersion={#BuildVersion}
AppPublisher=ISOLITH
UninstallDisplayName={#Product}
UninstallDisplayIcon={app}\{#Editor}
VersionInfoVersion={#BuildVersion}.0
VersionInfoDescription={#Product} Setup
VersionInfoProductName={#Product}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\ISOLITH
DisableDirPage=no
DisableProgramGroupPage=yes
DisableWelcomePage=no
WizardStyle=modern
WizardImageFile={#Artwork}\Welcome.bmp
WizardSmallImageFile={#Artwork}\Header.bmp
WizardImageStretch=yes
SetupIconFile=..\assets\branding\ISOLITH.ico
OutputBaseFilename=ISOLITH-Editor-{#BuildVersion}-win-x64-Setup
Compression=lzma2/fast
SolidCompression=yes
RestartApplications=no
CloseApplications=no

[Messages]
WelcomeLabel2=Install [name/ver] for your Windows account.%n%nIncludes CUDA and DirectX 12, MountainCaves, Canyon, Mountain and SplineGallery. Your projects remain in your personal folders.%n%nClose the editor before continuing.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Only staged runtime inputs and read-only seeds are owned by Setup.
Source: "{#Package}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{userprograms}\ISOLITH Cinematic MountainCaves"; Filename: "{app}\LaunchCinematicMountainCaves.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\{#Editor}"
Name: "{userprograms}\{#Product}"; Filename: "{app}\{#Editor}"; Parameters: "{#Startup}"; WorkingDir: "{app}"
Name: "{userdesktop}\{#Product}"; Filename: "{app}\{#Editor}"; Parameters: "{#Startup}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#Editor}"; Parameters: "{#Startup}"; Description: "{cm:LaunchProgram,{#Product}}"; WorkingDir: "{app}"; Flags: nowait postinstall unchecked skipifsilent

[Code]
function DirIsEmpty(const Directory: String): Boolean;
var
  Item: TFindRec;
begin
  Result := True;
  if FindFirst(AddBackslash(Directory) + '*', Item) then
  try
    repeat
      if (Item.Name <> '.') and (Item.Name <> '..') then begin
        Result := False;
        exit;
      end;
    until not FindNext(Item);
  finally
    FindClose(Item);
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Target, Previous: String;
begin
  Result := '';
  Target := AddBackslash(ExpandConstant('{app}'));
  { Never claim a portable copy or an existing project as an installation.
    Only the registered per-user install may be upgraded in place. }
  if RegQueryStringValue(HKCU,
    'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#ProductId}_is1',
    'InstallLocation', Previous) and
    (CompareText(AddBackslash(Previous), Target) = 0) and
    FileExists(Target + 'config\isolith.version') then
    exit;
  if DirExists(Target) and not DirIsEmpty(Target) then
    Result := 'Choose an empty folder to protect your existing files.';
end;
