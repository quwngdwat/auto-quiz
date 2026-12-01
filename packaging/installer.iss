; Per-user install (no administrator rights). The uninstaller is created automatically.
; User data stays in %APPDATA%\AutoSolve; API keys stay in Windows Credential Manager.
#ifndef AppVersion
  #define AppVersion "2.0.0"
#endif
[Setup]
AppId={{7C0B6A52-6E55-4F0B-9B2E-3A5C1D9E4A11}
AppName=Auto Solve
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\AutoSolve
DefaultGroupName=Auto Solve
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=AutoSolve-Setup-{#AppVersion}
LicenseFile=..\LICENSE
[Files]
Source: "..\dist\AutoSolve\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{group}\Auto Solve"; Filename: "{app}\AutoSolve.exe"
Name: "{group}\Uninstall Auto Solve"; Filename: "{uninstallexe}"
