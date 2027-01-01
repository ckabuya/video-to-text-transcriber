import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from tinyasr_backend import LANGUAGE_MODELS, TinyASRModel
from video_to_text import LANGUAGES, VideoToTextApp


class TinyASRTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.audio = Path(self.temp.name) / "audio.wav"
        with wave.open(str(self.audio), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0\0" * 1600)
        self.model = TinyASRModel.__new__(TinyASRModel)
        self.model.runner = "unused"
        self.model.model = "unused"
        self.model.vad = "unused"
        self.model.language = "en"
        self.model.cancel_event = threading.Event()

    def run_helper(self, code):
        original_popen = subprocess.Popen

        def fake_runner(args, **kwargs):
            return original_popen([sys.executable, "-c", code], **kwargs)

        with patch("tinyasr_backend.subprocess.Popen", side_effect=fake_runner):
            return list(self.model._transcribe(str(self.audio)))

    def test_selected_languages_have_models(self):
        self.assertEqual({code for _, code in LANGUAGES if code}, set(LANGUAGE_MODELS))

    def test_words_timestamps_and_join_flags_are_preserved(self):
        segments = self.run_helper(
            "import sys; sys.stdin.buffer.read(); "
            "print('[{\"text\":\"Hello\",\"start\":0.1,\"end\":0.2,\"join\":false},"
            "{\"text\":\"!\",\"start\":0.2,\"end\":0.3,\"join\":true}]')"
        )
        self.assertEqual(segments[0].text, "Hello!")
        self.assertTrue(segments[0].words[1].join)
        self.assertEqual((segments[0].start, segments[0].end), (0.1, 0.3))

    def test_native_error_is_not_hidden_by_broken_pipe(self):
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            self.run_helper("import sys; sys.stderr.write('model failed'); sys.exit(2)")

    def test_decoder_error_is_reported(self):
        self.audio.unlink()
        with self.assertRaisesRegex(RuntimeError, "audio processing failed"):
            self.run_helper("import sys; sys.stdin.buffer.read()")

    def test_cancel_stops_native_process(self):
        self.model.cancel_event.set()
        self.assertEqual(self.run_helper("import time; time.sleep(30)"), [])

    def test_joined_words_are_saved_without_added_spaces(self):
        output = Path(self.temp.name) / "output.txt"
        app = VideoToTextApp.__new__(VideoToTextApp)
        text = app.save_file(output, [
            {"start": 0, "end": 1, "text": "Hello"},
            {"start": 1, "end": 2, "text": "!", "join": True},
            {"start": 2, "end": 3, "text": "World"},
        ], "audio.wav", "en", ".txt", False)
        self.assertTrue(text.endswith("Hello! World"))
        self.assertEqual(output.read_text(encoding="utf-8"), text)


if __name__ == "__main__":
    unittest.main()
