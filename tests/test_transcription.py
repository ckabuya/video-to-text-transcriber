import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from video_to_text import VideoToTextApp


class TranscriptionWorkerTests(unittest.TestCase):
    def setUp(self):
        self.app = VideoToTextApp.__new__(VideoToTextApp)
        self.app.messages = queue.Queue()
        self.app.cancel_event = threading.Event()
        self.app.file_queue = [{"path": Path("recording.mp4"), "id": "1"}]
        self.app.save_file = Mock()
        self.info = SimpleNamespace(language="en", duration=3)

    def run_worker(self, model, word_timestamps=False):
        with patch("video_to_text.WhisperModel", return_value=model):
            self.app.transcription_worker("base", "en", True, word_timestamps, ".srt", False, "")
        messages = []
        while not self.app.messages.empty():
            messages.append(self.app.messages.get_nowait())
        return messages

    def test_word_timestamps_are_saved_instead_of_segment_timestamps(self):
        words = [
            SimpleNamespace(start=0.1, end=0.4, word=" Hello"),
            SimpleNamespace(start=0.5, end=0.9, word=" world."),
        ]
        segment = SimpleNamespace(start=0, end=1, text=" Hello world.", words=words)
        model = Mock()
        model.transcribe.return_value = (iter([segment]), self.info)

        messages = self.run_worker(model, word_timestamps=True)

        saved_segments = self.app.save_file.call_args.args[1]
        self.assertEqual(saved_segments, [
            {"start": 0.1, "end": 0.4, "text": " Hello"},
            {"start": 0.5, "end": 0.9, "text": " world."},
        ])
        self.assertIn(("batch_done", 1, 0, 0), messages)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "recording.srt"
            VideoToTextApp.save_file(self.app, output, saved_segments, "recording.mp4", "en", ".srt", True)
            self.assertIn("00:00:00,100 --> 00:00:00,400\nHello", output.read_text(encoding="utf-8"))

    def test_failed_files_are_reported_with_details(self):
        model = Mock()
        model.transcribe.side_effect = ValueError("invalid audio")

        messages = self.run_worker(model)

        self.assertIn(("update_status", "1", "Error", "invalid audio"), messages)
        self.assertIn(("batch_done", 0, 1, 0), messages)
        self.app.save_file.assert_not_called()

    def test_tinyasr_worker_uses_selected_language_and_word_join(self):
        words = [
            SimpleNamespace(start=0.1, end=0.2, word="Hello", join=False),
            SimpleNamespace(start=0.2, end=0.3, word="!", join=True),
        ]
        model = Mock()
        model.transcribe.return_value = (iter([
            SimpleNamespace(start=0.1, end=0.3, text="Hello!", words=words)
        ]), self.info)
        with patch("video_to_text.TinyASRModel", return_value=model) as factory:
            self.app.transcription_worker("base", "en", False, True, ".txt", True, "", "TinyASR")
        factory.assert_called_once_with("en", None, self.app.cancel_event)
        self.assertEqual(self.app.save_file.call_args.args[1], [
            {"start": 0.1, "end": 0.2, "text": "Hello"},
            {"start": 0.2, "end": 0.3, "text": "!", "join": True},
        ])

    def test_cancelled_files_are_not_reported_as_success(self):
        self.app.cancel_event.set()

        messages = self.run_worker(Mock())

        self.assertIn(("update_status", "1", "Cancelled"), messages)
        self.assertIn(("batch_done", 0, 0, 1), messages)
        self.app.save_file.assert_not_called()

    def test_batch_summary_warns_and_retains_file_errors(self):
        self.app.root = Mock()
        self.app.queue_tree = Mock()
        self.app.progress = {}
        self.app.start_button = Mock()
        self.app.cancel_button = Mock()
        self.app.status = Mock()
        self.app.editor_item = None
        self.app.editor = Mock()
        self.app.save_button = Mock()
        self.app.save_as_button = Mock()
        self.app.messages.put(("update_status", "1", "Error", "invalid audio"))
        self.app.messages.put(("batch_done", 0, 1, 0))

        with patch("video_to_text.messagebox.showwarning") as warning:
            self.app.process_messages()

        self.assertEqual(self.app.file_queue[0]["error"], "invalid audio")
        warning.assert_called_once_with("Batch Finished", "Batch finished: 0 succeeded, 1 failed, 0 cancelled.")


if __name__ == "__main__":
    unittest.main()
