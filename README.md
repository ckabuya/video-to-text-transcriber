# Video-to-Text Transcriber

A free Windows desktop application for converting video and audio recordings into text using faster-whisper.
 
![App Screenshot](screenshots/mainscreen_v2.1.0.png)

## Features

- Queue video and audio files using a file browser or drag-and-drop.
- Select a Whisper model and language, or automatically detect the language.
- Generate TXT, SRT or VTT files with segment or word-level timestamps.
- Save transcripts beside their source files and preview them in the app.
- Optionally use an NVIDIA GPU and choose a model download folder.
- Run transcription locally on your computer.
- Display batch processing status and progress.

## Requirements

- Windows
- Internet access for the initial Whisper model download
- Python 3.11 for running from source

## Run from source

```bash
python -m venv myenv
myenv\Scripts\activate
python -m pip install -r requirements.txt
python video_to_text.py
```

## Download for Windows

Visit the repository's **Releases** page and download the installer or portable ZIP.

Run the installer, or extract the ZIP file and run `VideoToText.exe`.

The first run may take longer while the selected Whisper model is downloaded. The application requires sufficient memory and disk space for the selected model.

## Privacy

Transcription is performed locally using Whisper. The application does not intentionally upload recordings to a transcription service. An internet connection may be used to download model files.

## Limitations

Transcription speed and accuracy depend on the selected model, recording quality, language, background noise and available hardware. The application does not guarantee perfect transcription.

Output files are written beside the source files and existing files with the same name are overwritten. The transcript viewer does not save edits.

GPU acceleration requires compatible NVIDIA CUDA libraries. If loading the model on the GPU fails, the app attempts to use the CPU.

## Licence

No project licence file is currently included. Third-party components have their own licences.

See the [Roadmap](ROADMAP.md) for upcoming features.