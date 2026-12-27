"""Regression tests: Package.unpack skips macOS AppleDouble (._* / __MACOSX) entries."""

import tarfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from batch_scanner.fetch import Package


class TestFetchMacOSMetadataSkip(unittest.TestCase):
    def test_unpack_zip_skips_macosx_appledouble_entries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            zpath = root / "supp.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("__MACOSX/._Figure1.png", b"\x00\x05\x16\x07appledouble")
                zf.writestr("__MACOSX/subdir/._SourceData.xlsx", b"\x00\x05\x16\x07appledouble")
                zf.writestr("._Figure1.png", b"\x00\x05\x16\x07appledouble")
                zf.writestr("Figure1.png", b"\x89PNG\r\n\x1a\nvalid-bytes")
            Package(root).unpack("supp.zip")
            names = sorted(p.name for p in root.iterdir())
            self.assertEqual(len(names), 1)
            self.assertTrue(names[0].endswith("Figure1.png"))
            self.assertNotIn("._", names[0])

    def test_unpack_zip_skips_appledouble_nested_zip(self):
        """A macOS ._* resource fork for a nested .zip is not a valid zip and would crash recursive unpack."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            zpath = root / "outer.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("__MACOSX/._inner.zip", b"\x00\x05\x16\x07not-a-zip")
                zf.writestr("._inner.zip", b"\x00\x05\x16\x07not-a-zip")
                zf.writestr("data.csv", b"a,b\n1,2\n")
            Package(root).unpack("outer.zip")
            names = sorted(p.name for p in root.iterdir())
            self.assertEqual(len(names), 1)
            self.assertTrue(names[0].endswith("data.csv"))

    def test_unpack_tgz_skips_macosx_appledouble_entries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpath = root / "supp.tar.gz"
            with tarfile.open(tpath, "w:gz") as tf:
                for arcname, data in [
                    ("__MACOSX/._blot.png", b"\x00\x05\x16\x07appledouble"),
                    ("subdir/._blot.png", b"\x00\x05\x16\x07appledouble"),
                    ("subdir/blot.png", b"\x89PNG\r\n\x1a\nvalid-bytes"),
                ]:
                    info = tarfile.TarInfo(arcname)
                    info.size = len(data)
                    tf.addfile(info, BytesIO(data))
            Package(root).unpack("supp.tar.gz")
            names = sorted(p.name for p in root.iterdir())
            self.assertEqual(len(names), 1)
            self.assertTrue(names[0].endswith("blot.png"))
            self.assertNotIn("._", names[0])


if __name__ == "__main__":
    unittest.main()
