import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from video_to_text import VideoToTextApp


class TextBuffer:
    def __init__(self):
        self.text = ""

    def config(self, **kwargs):
        pass

    def delete(self, start, end):
        self.text = ""

    def insert(self, index, text):
        self.text += text

    def get(self, start, end):
        return self.text


class TranscriptEditorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.app = VideoToTextApp.__new__(VideoToTextApp)
        self.app.running = False
        self.app.editor_item = None
        self.app.editor = TextBuffer()
        self.app.save_button = Mock()
        self.app.save_as_button = Mock()
        self.app.status = Mock()
        self.app.queue_tree = Mock()
        self.app.engine_name = Mock()
        self.app.engine_name.get.return_value = "Whisper"
        self.app.file_queue = [self.make_item("first", ".txt", "Header\n\nFirst\n"),
                               self.make_item("second", ".srt", "1\n00:00:00,000 --> 00:00:01,000\nSecond\n")]

    def make_item(self, name, suffix, text):
        source = self.directory / f"{name}.mp4"
        source.write_bytes(b"source")
        output = source.with_suffix(suffix)
        output.write_text(text, encoding="utf-8", newline="")
        return {"id": name, "path": source, "status": "Done",
                "output_path": output, "text": text, "saved_text": text}

    def select(self, item):
        self.app.queue_tree.selection.return_value = (item["id"],)
        self.app.on_queue_select(None)

    def test_switching_files_retains_drafts_and_save_writes_full_text(self):
        first, second = self.app.file_queue
        self.select(first)
        self.app.editor.text = "Header\n\nEdited first\n"
        self.select(second)
        self.app.editor.text = "Edited second\n"
        self.select(first)

        self.assertEqual(self.app.editor.text, "Header\n\nEdited first\n")
        self.app.save_transcript()
        self.assertEqual(first["output_path"].read_text(encoding="utf-8"), "Header\n\nEdited first\n")
        self.select(second)
        self.assertEqual(self.app.editor.text, "Edited second\n")

    def test_save_as_writes_copy_and_changes_save_destination(self):
        first = self.app.file_queue[0]
        original = first["output_path"]
        copy = self.directory / "copy.txt"
        self.select(first)
        self.app.editor.text = "Edited\n"
        with patch("video_to_text.filedialog.asksaveasfilename", return_value=str(copy)):
            self.app.save_transcript_as()

        self.assertEqual(original.read_text(encoding="utf-8"), "Header\n\nFirst\n")
        self.assertEqual(copy.read_text(encoding="utf-8"), "Edited\n")
        self.app.editor.text = "Edited again\n"
        self.app.save_transcript()
        self.assertEqual(copy.read_text(encoding="utf-8"), "Edited again\n")

    def test_failed_write_preserves_original_and_draft(self):
        first = self.app.file_queue[0]
        self.select(first)
        self.app.editor.text = "Unsaved draft"
        before = set(self.directory.iterdir())
        with patch("video_to_text.os.replace", side_effect=PermissionError("locked")), \
             patch("video_to_text.messagebox.showerror") as error:
            self.app.save_transcript()

        self.assertEqual(first["output_path"].read_text(encoding="utf-8"), "Header\n\nFirst\n")
        self.assertEqual(first["text"], "Unsaved draft")
        self.assertEqual(first["saved_text"], "Header\n\nFirst\n")
        self.assertEqual(set(self.directory.iterdir()), before)
        error.assert_called_once()

    def test_externally_changed_transcript_is_not_overwritten_without_confirmation(self):
        first = self.app.file_queue[0]
        self.select(first)
        self.app.editor.text = "My draft"
        first["output_path"].write_text("External change", encoding="utf-8")
        with patch("video_to_text.messagebox.askyesno", return_value=False):
            self.app.save_transcript()

        self.assertEqual(first["output_path"].read_text(encoding="utf-8"), "External change")
        self.assertEqual(first["text"], "My draft")

    def test_cancelled_unsaved_changes_prompt_keeps_queue_and_draft(self):
        first = self.app.file_queue[0]
        self.select(first)
        self.app.editor.text = "Unsaved draft"
        with patch("video_to_text.messagebox.askyesnocancel", return_value=None):
            self.app.clear_queue()

        self.assertEqual(len(self.app.file_queue), 2)
        self.assertEqual(first["text"], "Unsaved draft")
        self.app.queue_tree.delete.assert_not_called()

    def test_save_as_rejects_a_different_format(self):
        first = self.app.file_queue[0]
        self.select(first)
        target = self.directory / "copy.srt"
        with patch("video_to_text.filedialog.asksaveasfilename", return_value=str(target)), \
             patch("video_to_text.messagebox.showerror") as error:
            self.app.save_transcript_as()

        self.assertFalse(target.exists())
        error.assert_called_once()

    def test_worker_result_keeps_its_file_and_format(self):
        first, second = self.app.file_queue
        self.app.messages = queue.Queue()
        self.app.root = Mock()
        self.select(first)
        self.app.running = True
        self.app.output_format = Mock()
        self.app.output_format.get.return_value = ".txt"
        result = "1\n00:00:00,000 --> 00:00:01,000\nNew\n"
        self.app.messages.put(("update_editor", second["id"], second["output_path"], result))
        self.app.process_messages()

        self.assertIs(self.app.editor_item, second)
        self.assertEqual(self.app.editor.text, result)
        self.assertEqual(first["text"], "Header\n\nFirst\n")

    def test_duplicate_batch_outputs_are_rejected(self):
        first = self.app.file_queue[0]
        self.app.file_queue[1]["path"] = first["path"].with_suffix(".wav")
        self.app.output_format = Mock()
        self.app.output_format.get.return_value = ".txt"
        with patch("video_to_text.messagebox.showerror") as error:
            self.app.start_transcription()

        self.assertFalse(self.app.running)
        error.assert_called_once()

    def test_declining_batch_overwrite_keeps_draft(self):
        first = self.app.file_queue[0]
        self.select(first)
        self.app.editor.text = "Unsaved draft"
        self.app.output_format = Mock()
        self.app.output_format.get.return_value = ".txt"
        with patch("video_to_text.messagebox.askyesnocancel", return_value=False), \
             patch("video_to_text.messagebox.askyesno", return_value=False):
            self.app.start_transcription()

        self.assertFalse(self.app.running)
        self.assertEqual(self.app.editor.text, "Unsaved draft")
        self.assertEqual(first["text"], "Unsaved draft")
        self.assertEqual(first["output_path"].read_text(encoding="utf-8"), "Header\n\nFirst\n")

    def test_batch_checks_overwrite_after_saving_a_missing_output(self):
        first = self.app.file_queue[0]
        self.select(first)
        first["output_path"].unlink()
        self.app.editor.text = "Saved draft"
        self.app.output_format = Mock()
        self.app.output_format.get.return_value = ".txt"
        with patch("video_to_text.messagebox.askyesnocancel", return_value=True), \
             patch("video_to_text.messagebox.askyesno", return_value=False) as overwrite:
            self.app.start_transcription()

        self.assertFalse(self.app.running)
        self.assertEqual(first["output_path"].read_text(encoding="utf-8"), "Saved draft")
        overwrite.assert_called_once()

    def test_close_can_save_an_unsaved_draft(self):
        first = self.app.file_queue[0]
        self.app.root = Mock()
        self.select(first)
        self.app.editor.text = "Saved on exit"
        with patch("video_to_text.messagebox.askyesnocancel", return_value=True):
            self.app.close_application()

        self.assertEqual(first["output_path"].read_text(encoding="utf-8"), "Saved on exit")
        self.app.root.destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
