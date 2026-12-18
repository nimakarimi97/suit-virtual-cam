; Per-user installer: no admin rights required for the app itself.
; The OBS Virtual Camera driver is a separate install (see README_WINDOWS.md).
#define AppName "Suit Virtual Cam"
#define AppVersion "0.2.0"
#define AppExe "SuitVirtualCam.exe"

[Setup]
AppId={{8F3A2C41-6B7E-4D2A-9C15-2E4F6A8B0D31}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\SuitVirtualCam
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\..\dist
OutputBaseFilename=SuitVirtualCam-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName={#AppName}

[Tasks]
Name: "autostart"; Description: "Start automatically when I sign in"; Flags: unchecked
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "..\..\dist\SuitVirtualCam\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{userprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; Parameters: "--preview"
Name: "{userdesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Parameters: "--preview"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; \
  ValueType: string; ValueName: "SuitVirtualCam"; \
  ValueData: """{app}\{#AppExe}"" --preview"; Tasks: autostart; \
  Flags: uninsdeletevalue

[Run]
Filename: "{app}\{#AppExe}"; Parameters: "--preview"; \
  Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent
