"""
Targeted hardening tests for app/services/video.py.

Each test documents the failure mode it guards against:

- Final/concat outputs must never be published (or reported as success) when
  the encoder produced no bytes, even if the atomic rename would succeed.
- Empty or zero-duration inputs must fail loudly instead of being silently
  dropped into an empty, successful-looking render.
- Closing a composite clip must run a single cyclic GC at the outermost call,
  not one full GC per child node (quadratic on deep composites).
- A single unreadable material must not abort preprocessing of the batch;
  the caller learns about the failure from the (smaller) returned list.
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# add project root to python path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.models.schema import MaterialInfo
from app.services import video as vd
from app.utils import utils


class TestOutputVerification(unittest.TestCase):
    def test_verify_output_file_rejects_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "was not created"):
                vd._verify_output_file(os.path.join(tmp, "missing.mp4"))

    def test_verify_output_file_rejects_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "empty.mp4")
            Path(target).write_bytes(b"")
            with self.assertRaisesRegex(RuntimeError, "empty"):
                vd._verify_output_file(target)

    def test_verify_output_file_accepts_non_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "ok.mp4")
            Path(target).write_bytes(b"mp4")
            vd._verify_output_file(target)  # must not raise

    def test_atomic_publish_rejects_zero_byte_encode(self):
        """An encoder that exits 0 but writes nothing must not be published."""

        class ZeroByteClip:
            def write_videofile(self, output_file, codec, **_kwargs):
                Path(output_file).touch()  # creates a zero-byte file

        with tempfile.TemporaryDirectory() as tmp:
            final_path = os.path.join(tmp, "final.mp4")
            with self.assertRaisesRegex(RuntimeError, "empty|not created"):
                vd._write_videofile_with_codec_fallback(
                    ZeroByteClip(),
                    final_path,
                    codec="libx264",
                    atomic_output=True,
                )
            # The final path must not exist and no temp files may linger.
            self.assertFalse(os.path.exists(final_path))
            self.assertEqual(os.listdir(tmp), [])

    def test_atomic_publish_rejects_missing_encode_output(self):
        """An encoder that 'succeeds' without creating the file must fail."""

        class NoOpClip:
            def write_videofile(self, output_file, codec, **_kwargs):
                return None  # silently produces nothing

        with tempfile.TemporaryDirectory() as tmp:
            final_path = os.path.join(tmp, "final.mp4")
            with self.assertRaisesRegex(RuntimeError, "not created|empty"):
                vd._write_videofile_with_codec_fallback(
                    NoOpClip(),
                    final_path,
                    codec="libx264",
                    atomic_output=True,
                )
            self.assertFalse(os.path.exists(final_path))
            self.assertEqual(os.listdir(tmp), [])

    def test_concat_missing_output_raises_and_leaves_no_file(self):
        """ffmpeg exiting 0 without writing output must surface as an error."""

        class _OkProcess:
            returncode = 0
            stdout = ""
            stderr = ""

        with tempfile.TemporaryDirectory() as tmp:
            clip = os.path.join(tmp, "clip.mp4")
            Path(clip).write_bytes(b"fake")
            output_file = os.path.join(tmp, "combined.mp4")
            with (
                patch.object(vd, "_get_effective_video_codec", return_value="libx264"),
                patch.object(
                    vd, "_run_concat_with_heartbeat", return_value=_OkProcess()
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "not created|empty"):
                    vd.concat_video_clips_with_ffmpeg(
                        clip_files=[clip],
                        output_file=output_file,
                        threads=1,
                        output_dir=tmp,
                    )
            self.assertFalse(os.path.exists(output_file))


class TestCombineVideosInputValidation(unittest.TestCase):
    def test_empty_material_list_raises(self):
        """Empty input must not silently 'succeed' with a missing output file."""

        class FakeAudioClip:
            duration = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(vd, "AudioFileClip", return_value=FakeAudioClip()):
                with self.assertRaisesRegex(RuntimeError, "no input materials"):
                    vd.combine_videos(
                        combined_video_path=os.path.join(tmp, "combined.mp4"),
                        video_paths=[],
                        audio_file="audio.mp3",
                    )
            self.assertFalse(os.path.exists(os.path.join(tmp, "combined.mp4")))

    def test_zero_duration_clip_is_rejected(self):
        """A source whose container reports zero duration must be skipped."""

        class ZeroDurationClip:
            duration = 0
            size = (640, 360)

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(vd, "AudioFileClip") as audio_mock,
                patch.object(
                    vd, "_open_video_clip_quietly", return_value=ZeroDurationClip()
                ),
            ):
                audio_mock.return_value.duration = 1.0
                with self.assertRaisesRegex(RuntimeError, "no readable video clips"):
                    vd.combine_videos(
                        combined_video_path=os.path.join(tmp, "combined.mp4"),
                        video_paths=["zero.mp4"],
                        audio_file="audio.mp3",
                    )
            self.assertFalse(os.path.exists(os.path.join(tmp, "combined.mp4")))


class TestCloseClip(unittest.TestCase):
    def test_gc_collect_runs_once_for_nested_composites(self):
        """Nested composites must not trigger one full GC per child node."""

        class FakeReader:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        class FakeClip:
            def __init__(self, children=()):
                self.reader = FakeReader()
                self.audio = None
                self.mask = None
                self.clips = list(children)

        leaf_a, leaf_b = FakeClip(), FakeClip()
        mid = FakeClip([leaf_a, leaf_b])
        root = FakeClip([mid, FakeClip()])

        collect_calls = []
        with patch.object(vd.gc, "collect", lambda: collect_calls.append(1)):
            vd.close_clip(root)

        self.assertEqual(len(collect_calls), 1)
        self.assertTrue(leaf_a.reader.closed)
        self.assertTrue(mid.reader.closed)
        self.assertTrue(root.reader.closed)


class TestPreprocessVideoResilience(unittest.TestCase):
    def test_failed_material_is_skipped_not_fatal(self):
        """A render failure for one material must not abort the batch."""
        resources = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "resources", "1.png"
        )
        if not os.path.exists(resources):
            self.skipTest("test image missing")

        local_videos_dir = utils.storage_dir("local_videos", create=True)
        safe_path = os.path.join(local_videos_dir, "test-hardening-skip.png")
        shutil.copy2(resources, safe_path)
        try:
            material = MaterialInfo(provider="local", url=os.path.basename(safe_path))
            with patch.object(
                vd,
                "render_image_zoom_video",
                side_effect=RuntimeError("boom"),
            ):
                result = vd.preprocess_video([material], clip_duration=1)
            self.assertEqual(result, [])
        finally:
            if os.path.exists(safe_path):
                os.remove(safe_path)


if __name__ == "__main__":
    unittest.main()
