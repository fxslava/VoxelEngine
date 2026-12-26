; Compile only against the fresh staging tree built by Build-Installer.ps1.
#if VER < EncodeVer(6, 3) || VER >= EncodeVer(8, 0)
  #error Inno Setup 6.3 or later in the 6.x or 7.x series is required.
#endif

#define Product "ISOLITH Editor"
#define ProductId "ISOLITH.Editor"
#ifdef DualBackend
  #define Editor "EditorApp.exe"
  #define Startup "--backend auto --scene assets/scenes/Foundry.scene"
#else
  #define Editor "VoxelEditor.exe"
  #define Startup ""
#endif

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
Compression=lzma2/normal
SolidCompression=yes
RestartApplications=no
CloseApplications=no

[Messages]
#ifdef VirtualMaterials
WelcomeLabel2=This will install [name/ver] for your Windows account.%n%nIncludes CUDA and DirectX 12 editors, Foundry, Canyon, Mountain and the excavated rock section. CUDA requires a compatible NVIDIA driver.%n%nClose the editor before continuing.
#elif defined(DualBackend)
WelcomeLabel2=This will install [name/ver] for your Windows account.%n%nIncludes CUDA and DirectX 12 editors, Foundry, Canyon and MountainVirtual. The CUDA backend needs a compatible NVIDIA driver.%n%nClose the editor before continuing.
#else
WelcomeLabel2=This will install [name/ver] for your Windows account.%n%nThe editor includes the Foundry sample scene and requires a DirectX 12 graphics driver.%n%nClose the editor before continuing.
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Only staged runtime inputs and read-only seeds are owned by Setup.
Source: "{#Package}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{userprograms}\{#Product}"; Filename: "{app}\{#Editor}"; Parameters: "{#Startup}"; WorkingDir: "{app}"
Name: "{userdesktop}\{#Product}"; Filename: "{app}\{#Editor}"; Parameters: "{#Startup}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#Editor}"; Parameters: "{#Startup}"; Description: "{cm:LaunchProgram,{#Product}}"; WorkingDir: "{app}"; Flags: nowait postinstall unchecked skipifsilent

[Code]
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
  if FileExists(Target + '{#Editor}') or DirExists(Target + 'assets') or
    DirExists(Target + 'seed') or DirExists(Target + 'config') then
    Result := 'Choose an empty folder to protect your existing files.';
end;
