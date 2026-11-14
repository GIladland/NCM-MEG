import tempfile
from pathlib import Path
import unittest
from brainncm.recording_identity import training_identities,exclude_held


class RecordingIdentityTests(unittest.TestCase):
    def test_device_numbers_may_change_but_aliases_still_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'train.h5';p.write_bytes(b'example');p=p.resolve()
            s=p.stat();record={'path':str(p),'device':s.st_dev+123,'inode':s.st_ino,'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
            current=training_identities([record])
            self.assertEqual(current,{(s.st_dev,s.st_ino)})
            alias=Path(tmp)/'held_alias.h5';alias.symlink_to(p)
            with self.assertRaises(ValueError):exclude_held(current,[alias])
            p.write_bytes(b'changed size')
            with self.assertRaises(ValueError):training_identities([record])


if __name__=='__main__':unittest.main()
