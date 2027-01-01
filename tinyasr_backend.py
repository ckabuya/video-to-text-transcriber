import gzip
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
from huggingface_hub import hf_hub_download


MODEL_REVISION = "688bb321efd4609a4ff1378647faba0a6ce4e48e"
MODEL_REPOSITORY = "TelegramMessenger/TinyASR"

# Codes correspond to the existing language selector; the second value is
# the specific language or script passed to TinyASR.
LANGUAGE_MODELS = {
    "en": ("en-ru-uk", "en"), "ru": ("en-ru-uk", "ru"), "uk": ("en-ru-uk", "uk"),
    "es": ("en-es-it-pt", "es"), "it": ("en-es-it-pt", "it"), "pt": ("en-es-it-pt", "pt"),
    "fr": ("fr-de", "fr"), "de": ("fr-de", "de"),
    "nl": ("nl-sv-no-da-is-af", "nl"), "sv": ("nl-sv-no-da-is-af", "sv"),
    "no": ("nl-sv-no-da-is-af", "no-Bokmål"), "da": ("nl-sv-no-da-is-af", "da"),
    "pl": ("pl-cs-sk", "pl"), "cs": ("pl-cs-sk", "cs"),
    "ro": ("ro-sq", "ro"), "hu": ("hu-fi-et", "hu"), "fi": ("hu-fi-et", "fi"),
    "el": ("el", "el"), "hi": ("hi-mr-ur", "hi-Deva"),
    "zh": ("zh", "zh-Hans"), "ja": ("ja", "ja"), "ko": ("ko", "ko"),
    "ar": ("ar", "ar"), "he": ("he", "he"),
    "id": ("id-ms", "id"), "vi": ("vi", "vi"), "th": ("th-lo", "th"),
    "tr": ("tr-az", "tr"),
}


@dataclass
class Word:
    start: float
    end: float
    word: str
    join: bool


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word]
    join: bool


def _unpack_model(filename, cache_dir):
    compressed = Path(hf_hub_download(
        MODEL_REPOSITORY, f"models/{filename}.gz", revision=MODEL_REVISION, cache_dir=cache_dir
    ))
    destination = compressed.with_suffix("")
    if not destination.is_file():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                temporary = Path(output.name)
                with gzip.open(compressed, "rb") as source:
                    shutil.copyfileobj(source, output)
            os.replace(temporary, destination)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return destination


def _find_runner():
    root = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    path = root / "tinyasr-runner.exe"
    if not path.is_file():
        raise FileNotFoundError(f"TinyASR runtime not found: {path}. See the README for build instructions.")
    result = subprocess.run(
        [str(path), "--version"], capture_output=True, text=True, check=True,
        timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.stdout.strip() != "10":
        raise RuntimeError("The installed TinyASR runtime is incompatible; expected API version 10.")
    return path


class TinyASRModel:
    def __init__(self, language, cache_dir, cancel_event):
        if language not in LANGUAGE_MODELS:
            raise ValueError("TinyASR requires a supported language selected manually.")
        model_name, self.language = LANGUAGE_MODELS[language]
        self.cancel_event = cancel_event
        self.runner = _find_runner()
        self.model = _unpack_model(f"{model_name}.tzf", cache_dir)
        self.vad = _unpack_model("silero_vad.onnx", cache_dir)

    def transcribe(self, path, language, word_timestamps, vad_filter):
        if LANGUAGE_MODELS.get(language, (None, None))[1] != self.language:
            raise ValueError("The selected language does not match the loaded TinyASR model.")
        with av.open(path, mode="r") as container:
            if not container.streams.audio:
                raise ValueError("The file contains no audio stream.")
            duration = (container.duration or 0) / av.time_base
        return self._transcribe(path), SimpleNamespace(language=language, duration=duration)

    def _feed_audio(self, path, process, events):
        try:
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
            with av.open(path, mode="r") as container:
                for frame in container.decode(audio=0):
                    if self.cancel_event.is_set():
                        return
                    frame.pts = None
                    for audio in resampler.resample(frame):
                        samples = np.ascontiguousarray(audio.to_ndarray().reshape(-1), dtype=np.float32)
                        process.stdin.write(samples.tobytes())
                if self.cancel_event.is_set():
                    return
                for audio in resampler.resample(None):
                    samples = np.ascontiguousarray(audio.to_ndarray().reshape(-1), dtype=np.float32)
                    process.stdin.write(samples.tobytes())
        except Exception as exc:
            events.put(("error", exc))
        finally:
            try:
                process.stdin.close()
            except OSError as exc:
                events.put(("error", exc))

    @staticmethod
    def _read_output(process, events):
        try:
            for line in process.stdout:
                events.put(("words", line))
        except OSError as exc:
            events.put(("error", exc))
        finally:
            events.put(("eof", None))

    def _transcribe(self, path):
        events = queue.Queue()
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                [str(self.runner), str(self.model), str(self.vad), self.language],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            feeder = threading.Thread(target=self._feed_audio, args=(path, process, events), daemon=True)
            reader = threading.Thread(target=self._read_output, args=(process, events), daemon=True)
            feeder.start()
            reader.start()
            try:
                audio_error = None
                while True:
                    if self.cancel_event.is_set():
                        return
                    try:
                        kind, value = events.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if kind == "error":
                        audio_error = audio_error or value
                        continue
                    if kind == "eof":
                        break
                    data = json.loads(value.decode("utf-8"))
                    words = [
                        Word(float(word["start"]), float(word["end"]), word["text"], word.get("join", False))
                        for word in data
                    ]
                    if words:
                        text = "".join(("" if index == 0 or word.join else " ") + word.word for index, word in enumerate(words))
                        yield Segment(words[0].start, words[-1].end, text, words, words[0].join)
                feeder.join(timeout=5)
                if feeder.is_alive():
                    raise RuntimeError("TinyASR audio decoder did not finish.")
                returncode = process.wait(timeout=10)
                while not events.empty():
                    kind, value = events.get_nowait()
                    if kind == "error":
                        audio_error = audio_error or value
                if returncode:
                    errors.seek(0)
                    detail = errors.read().decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"TinyASR failed ({returncode}): {detail or 'native process exited unexpectedly'}")
                if audio_error is not None:
                    raise RuntimeError(f"TinyASR audio processing failed: {audio_error}") from audio_error
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                feeder.join(timeout=5)
                reader.join(timeout=5)
                process.stdout.close()
