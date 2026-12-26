# Smartass VST v1.0.0.14 Release Notes

## Highlights

### Self-Contained Windows Installers
- **Zero VC++ Redistributable prerequisite:** All Release binaries (`Smartass VST.vst3`, `Smartass VST.exe`, `Smartass VST Demo.vst3`, `Smartass VST Demo.exe`) now statically link the MSVC runtime (`0` external VC++ runtime DLL imports).
- **Installer reliability fixes:**
  - Launches Standalone as the original non-elevated user (`runasoriginaluser`) so Windows Explorer drag-and-drop works immediately after install.
  - Detects locked `*.vst3` files in open DAWs before copying (`CloseApplicationsFilter=*.exe,*.dll,*.vst3,*.chm`).
  - Sets `UninstallDisplayIcon`, preserves hidden/system `.vst3` bundle folder icon attributes, and uses `https://grouvya.site/#apps`.
- **Automated release workflow:** Added `.github/workflows/release.yml` for Windows (Full + Demo `.exe` + optional Authenticode signing) and macOS Universal2 (AU + VST3 + Standalone + optional `codesign`) with combined `SHA256SUMS.txt`.

### Mixing, Mastering & DSP
- **New Delivery Targets:** Added **Broadcast (`-23 LUFS` EBU R128)** and **Vinyl Master (`-9 LUFS`, `<120 Hz` mono lock, sibilance guard)** across the plugin UI, APVTS, Master Summary, and `SmartassBatchCLI` (`--target broadcast|vinyl`).
- **Strict 4x Oversampled True-Peak Batch Guard:** Integrated latency-compensated `TruePeakLimiter` into offline batch stem exports so exported masters strictly honor the target `dBTP` ceiling.
- **Generalized Multi-Track Phase Alignment:** Extended layered phase polarity & micro-delay alignment to double-tracked guitars, stacked synths, keys, and percussion/overheads.
- **Reference-Guided 3-Band Width & Punch Matching:** Extended `ReferenceAnalyzer` with 3-band stereo width (`<200 Hz`, `200 Hz–2 kHz`, `>2 kHz`) and wired reference PLR punch steering into AutoMaster.
- **Asymmetric Frequency-Adaptive Dynamic Unmasking:** Fast attack into cuts with frequency-adaptive musical release on the 24-band surgical unmasking bank.
- **Automatic Sample-Rate Resampling in Codec Preview:** `prepareCodecAudition` automatically resamples preview audio to match the host sample rate with safe padded interpolation.
- **Offline Stem Alignment Diagnostics & Tail Padding:** Reports mixed sample-rate and stem-length mismatches upfront and supports `0–4s` reverb/delay tail padding (`--tail-sec` in CLI and `+2s Tail Padding` in Standalone).

### Studio UX & Diagnostics
- **Non-Destructive Full Proposal Audition:** Added **Audition Mix** in `MixReviewOverlay` to temporarily audition staged linked-track + master proposals live before applying, automatically reverting on stop or close.
- **Standalone Pre-Render Stem Inspector:** Dragging stems into Standalone opens an inspector showing file headers, alignment/rate warnings, per-stem include/exclude checkboxes, format selector, individual stems, alternate variants, and `+2s` tail padding.
- **Visual Overlays & Timeline:**
  - Before/After dashed 8-band spectrum contour + live 24-band gain-reduction bars with exact peak frequency & dB GR tags.
  - Real-time 64-point LUFS & Gain-Reduction timeline graph in Master Summary.
  - Non-intrusive Quick-Start onboarding card when idle/unlinked.
- **Faster Mixing Controls:**
  - Stem-group bus trim macros (`Drums`, `Bass`, `Synths`, `Vocals` `-1/+1 dB`) in Remote Mixer.
  - Quick-access footer buttons (`Verify`, `Compare`, `Revert`) and single-key shortcuts (`Space`, `B`, `M`, `1`–`5`).
  - IPC protocol/edition mismatch diagnostics in Session Diagnostics and the stage status banner.
  - 1-click **Export Diagnostic Report...** and opt-in **Check for Updates (GitHub Releases)...** in `Menu`.

## Windows x64 Installer Checksums (SHA-256)

| File | Size | SHA-256 |
| --- | ---: | --- |
| `SmartassVST_Setup_v1.0.0.14.exe` | 5,896,643 bytes (5.62 MB) | `800D9ED49080AE7B654846D8052B450A8F40310BDB5220014CBDFD17F712DFCA` |
| `SmartassVST_Demo_Setup_v1.0.0.14.exe` | 5,902,096 bytes (5.63 MB) | `717D91D04F7ABF428BE5AB6694B6E876CE28D05B6D2CA830A3E3DF3586110759` |
