; Smartass VST Demo (14-Day Trial) - AI Mix & Mastering Suite Windows Installer
; created with <3 by Grouvya! (https://www.revolut.me/grouvya)
; Built with Inno Setup 6

#define MyAppName "Smartass VST Demo"
#ifndef MyAppVersion
  #error "Build with build_vst3.ps1 to verify the current release binaries."
#endif
#define MyAppPublisher "Grouvya!"
#define MyAppURL "https://grouvya.site/#apps"
#define MyAppExeName "Smartass VST Demo.exe"
#define BuildRoot "..\build_msvc\AIAutoPanVSTDemo_artefacts\Release"

[Setup]
AppId={{4E91C7A3-82D4-4F6B-9A15-3C70E8B2D419}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
VersionInfoVersion={#MyAppVersion}
VersionInfoTextVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion} (14-Day Trial - created with <3 by Grouvya!)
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
OutputBaseFilename=SmartassVST_Demo_Setup_v{#MyAppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName={#MyAppName} ({#MyAppVersion} - 14-Day Trial)
UninstallDisplayIcon={commoncf64}\VST3\Smartass VST Demo.vst3\Plugin.ico
SetupIconFile=..\Resources\SmartassVST_Icon.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Types]
Name: "full"; Description: "Full Demo installation (VST3 Plugin + Standalone App - 14-Day Trial)"
Name: "vst3only"; Description: "VST3 Demo Plugin only (14-Day Trial)"
Name: "custom"; Description: "Custom installation"; Flags: iscustom

[Components]
Name: "vst3"; Description: "Smartass VST Demo VST3 Plugin (64-bit, C:\Program Files\Common Files\VST3)"; Types: full vst3only custom; Flags: fixed
Name: "standalone"; Description: "Smartass VST Demo Standalone App (14-Day Trial)"; Types: full custom

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Components: standalone; Flags: unchecked

[Dirs]
Name: "{commoncf64}\VST3\Smartass VST Demo.vst3"; Components: vst3; Attribs: system

[Files]
; Separate VST3 Demo bundle -> never overwrites full Smartass VST.vst3
Source: "{#BuildRoot}\VST3\Smartass VST Demo.vst3\*"; DestDir: "{commoncf64}\VST3\Smartass VST Demo.vst3"; Excludes: "desktop.ini"; Components: vst3; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#BuildRoot}\VST3\Smartass VST Demo.vst3\desktop.ini"; DestDir: "{commoncf64}\VST3\Smartass VST Demo.vst3"; Components: vst3; Attribs: hidden system; Flags: ignoreversion

; Standalone Demo application
Source: "{#BuildRoot}\Standalone\{#MyAppExeName}"; DestDir: "{app}"; Components: standalone; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Components: standalone
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon; Components: standalone

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName} Standalone"; Components: standalone; Flags: nowait postinstall skipifsilent runasoriginaluser
