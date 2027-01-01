# Video-to-Text Transcriber

A free Windows desktop application for converting video and audio recordings into text using faster-whisper or TinyASR.
 
![App Screenshot](screenshots/mainscreen_v2.1.0.png)

## Features

- Queue video and audio files using a file browser or drag-and-drop.
- Select a Whisper model and language, or automatically detect the language.
- Optionally use TinyASR with a manually selected language on the CPU.
- Generate TXT, SRT or VTT files with segment or word-level timestamps.
- Save transcripts beside their source files, then edit and save them in the app.
- Optionally use an NVIDIA GPU and choose a model download folder.
- Run transcription locally on your computer.
- Display batch processing status and progress.

## Requirements

- Windows
- Internet access for the initial model download
- Python 3.11 for running from source

## Run from source

```bash
python -m venv myenv
myenv\Scripts\activate
python -m pip install -r requirements.txt
python video_to_text.py
```

Whisper works without a native TinyASR build. To enable TinyASR when running
from source, install Rust with the Windows MSVC toolchain and Git, then build
the helper in PowerShell from the project directory:

```powershell
git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git tinyasr-source
git -C tinyasr-source sparse-checkout init --no-cone
git -C tinyasr-source sparse-checkout set Cargo.toml Cargo.lock LICENSE src
git -C tinyasr-source checkout 82df8aaa266baacd80f54f80459028dd24e55b31
cargo rustc --manifest-path tinyasr-source\Cargo.toml --release --lib --crate-type rlib
rustc native\tinyasr_runner.rs --edition=2021 --extern tinyasr=tinyasr-source\target\release\libtinyasr.rlib -L tinyasr-source\target\release\deps -C opt-level=3 -C panic=abort -C lto=thin -o tinyasr-runner.exe
.\tinyasr-runner.exe --version
```

The final command must print `10`. The Windows releases already include this helper.

## Download for Windows

Visit the repository's **Releases** page and download the installer or portable ZIP.

Run the installer, or extract the ZIP file and run `VideoToText.exe`.

Whisper is the default engine. For TinyASR, select the engine and a specific
language; automatic language detection and GPU acceleration are not available.
On first use, the selected language pack (approximately 30–38 MiB compressed)
and a shared voice-activity model are downloaded. Later runs can use the cached
models offline. The model download folder setting applies to both engines.

## Privacy

Transcription is performed locally. The application does not intentionally upload recordings to a transcription service. An internet connection may be used to download model files.

## Limitations

Transcription speed and accuracy depend on the selected model, recording quality, language, background noise and available hardware. The application does not guarantee perfect transcription.

Output files are written beside the source files. The app asks before overwriting existing output files. Select a completed file to edit its transcript; **Save** updates that file and **Save As** writes a copy and makes it the current save destination. Save As keeps the existing TXT, SRT or VTT format; it does not convert formats. Drafts are retained while switching files, but must be saved before exiting to keep them.

GPU acceleration requires compatible NVIDIA CUDA libraries. If loading the model on the GPU fails, the app attempts to use the CPU.

## Support

If you find this tool useful, you can optionally [sponsor its development on GitHub](https://github.com/sponsors/ckabuya).

## Licence

This project is licensed under the [MIT License](LICENSE). The TinyASR runtime
and models are Apache-2.0 licensed; the downloaded Silero VAD model is
MIT-licensed. Windows distributions include their licence texts. Other
third-party components have their own licences.

See the [Roadmap](ROADMAP.md) for upcoming features.