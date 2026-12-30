; Compile only against the fresh staging tree built by Build-Installer.ps1.
#if VER < EncodeVer(6, 3) || VER >= EncodeVer(8, 0)
  #error Inno Setup 6.3 or later in the 6.x or 7.x series is required.
#endif

#define Product "ISOLITH Editor"
#define ProductId "ISOLITH.Editor"
#define Editor "EditorApp.exe"
#define Startup "--backend dx12 --scene assets/scenes/Mountain.scene --initial-camera -105.47 32.24 17 .22 3"

[Setup]
AppId={code:InstallIdentity}
UsePreviousLanguage=no
Uninstallable=yes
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
DefaultDirName={code:DefaultPath}
DisableDirPage=no
DisableProgramGroupPage=yes
DisableWelcomePage=no
WizardStyle=modern
WizardImageFile={#Artwork}\Welcome.bmp
WizardSmallImageFile={#Artwork}\Header.bmp
WizardImageStretch=yes
SetupIconFile={#Package}\seed\assets\branding\ISOLITH.ico
OutputBaseFilename=ISOLITH-Editor-{#BuildVersion}-win-x64-Setup
Compression=lzma2/fast
SolidCompression=yes
RestartApplications=no
CloseApplications=no

[Messages]
WelcomeLabel2=Install [name/ver] for your Windows account.%n%nIncludes CUDA and DirectX 12, MountainCaves, Canyon, Mountain and SplineGallery. Your projects remain in your personal folders.%n%nClose the editor before continuing.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked; Check: NormalInstall

[Files]
; Only staged runtime inputs and read-only seeds are owned by Setup.
Source: "{#Package}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{userprograms}\ISOLITH Cinematic MountainCaves"; Filename: "{app}\LaunchCinematicMountainCaves.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\{#Editor}"; Check: NormalInstall
Name: "{userprograms}\{#Product}"; Filename: "{app}\{#Editor}"; Parameters: "{#Startup}"; WorkingDir: "{app}"; Check: NormalInstall
Name: "{userdesktop}\{#Product}"; Filename: "{app}\{#Editor}"; Parameters: "{#Startup}"; WorkingDir: "{app}"; Tasks: desktopicon; Check: NormalInstall

[Run]
Filename: "{app}\{#Editor}"; Parameters: "{#Startup}"; Description: "{cm:LaunchProgram,{#Product}}"; WorkingDir: "{app}"; Flags: nowait postinstall unchecked skipifsilent; Check: NormalInstall

[Code]
function NormalInstall: Boolean;
begin
  Result := ExpandConstant('{param:QUALIFY|0}') <> '1';
end;

function InstallIdentity(Param: String): String;
begin
  Result := '{#ProductId}';
  if not NormalInstall then Result := Result + '.Qualification';
end;

function DefaultPath(Param: String): String;
begin
  Result := ExpandConstant('{localappdata}\Programs\ISOLITH');
  if not NormalInstall then Result := Result + '-Qualification';
end;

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
  if not NormalInstall then begin
    { Qualification never upgrades an existing entry or targets the user's installation. }
    if RegKeyExists(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#ProductId}.Qualification_is1') or
       RegKeyExists(HKLM, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#ProductId}.Qualification_is1') then
      Result := 'A qualification install is already registered.'
    else if (CompareText(Target, AddBackslash(ExpandConstant('{localappdata}\Programs\ISOLITH'))) = 0) or
       (RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#ProductId}_is1',
          'InstallLocation', Previous) and (CompareText(Target, AddBackslash(Previous)) = 0)) or
       (DirExists(Target) and not DirIsEmpty(Target)) then
      Result := 'Choose an empty, independent folder for qualification.';
    exit;
  end;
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
