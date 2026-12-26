; Smartass VST - AI Mix & Mastering Suite Windows Installer
; created with <3 by Grouvya! (https://www.revolut.me/grouvya)
; Built with Inno Setup 6

#define MyAppName "Smartass VST"
#ifndef MyAppVersion
  #error "Build with build_vst3.ps1 to verify the current release binaries."
#endif
#define MyAppPublisher "Grouvya!"
#define MyAppURL "https://grouvya.site/#apps"
#define MyAppExeName "Smartass VST.exe"
#define BuildRoot "..\build_msvc\AIAutoPanVST_artefacts\Release"

[Setup]
AppId={{8D6B4E21-5F93-4A10-B7C2-94E02A71C5F8}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
VersionInfoVersion={#MyAppVersion}
VersionInfoTextVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion} (created with <3 by Grouvya!)
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
InfoBeforeFile=Prerequisites.txt
DefaultDirName={autopf}\{#MyAppPublisher}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
CloseApplications=yes
CloseApplicationsFilter=*.exe,*.dll,*.vst3,*.chm
OutputDir=..\dist
OutputBaseFilename=SmartassVST_Setup_v{#MyAppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName={#MyAppName} ({#MyAppVersion})
UninstallDisplayIcon={commoncf64}\VST3\Smartass VST.vst3\Plugin.ico
SetupIconFile=..\Resources\SmartassVST_Icon.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Types]
Name: "full"; Description: "Full installation (VST3 Plugin + Standalone App)"
Name: "vst3only"; Description: "VST3 Plugin only"
Name: "custom"; Description: "Custom installation"; Flags: iscustom

[Components]
Name: "vst3"; Description: "Smartass VST3 Plugin (64-bit, C:\Program Files\Common Files\VST3)"; Types: full vst3only custom; Flags: fixed
Name: "standalone"; Description: "Smartass VST Standalone App"; Types: full custom

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Components: standalone; Flags: unchecked

[Dirs]
Name: "{commoncf64}\VST3\Smartass VST.vst3"; Components: vst3; Attribs: system

[Files]
; VST3 bundle -> standard Windows VST3 directory scanned by Ableton, FL Studio, Cubase, Reaper, Bitwig, Studio One
Source: "{#BuildRoot}\VST3\Smartass VST.vst3\*"; DestDir: "{commoncf64}\VST3\Smartass VST.vst3"; Excludes: "desktop.ini"; Components: vst3; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#BuildRoot}\VST3\Smartass VST.vst3\desktop.ini"; DestDir: "{commoncf64}\VST3\Smartass VST.vst3"; Components: vst3; Attribs: hidden system; Flags: ignoreversion

; Standalone application
Source: "{#BuildRoot}\Standalone\{#MyAppExeName}"; DestDir: "{app}"; Components: standalone; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Components: standalone
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon; Components: standalone

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName} Standalone"; Components: standalone; Flags: nowait postinstall skipifsilent runasoriginaluser
