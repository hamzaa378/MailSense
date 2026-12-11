"""Source-only suite: preserve original tests, explicitly skip vendor-only checks."""
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR_TESTS = {
    'test_v04.IntegrationTests.test_actual_mime_worker',
    'test_v04.IntegrationTests.test_actual_disguised_attachment',
    'test_v04.IntegrationTests.test_magic_bytes',
}

class MissingVendorTest(unittest.TestCase):
    def test_vendor_omission_fails_closed(self):
        from test_v04 import mime
        from guard_bridge import scan
        report = scan(mime('notes.txt'))
        self.assertEqual(report['status'], 'incomplete')
        self.assertIsNone(report['verdict'])


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def main():
    os.chdir(ROOT)
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    missing = not (ROOT / 'vendor/mailguard/mailguard/inventory.py').is_file()
    suite = unittest.defaultTestLoader.discover(str(ROOT), pattern='test_*.py')
    tests = list(flatten(suite))
    if missing:
        ids = {test.id() for test in tests}
        if not VENDOR_TESTS <= ids:
            raise RuntimeError('Expected vendor-specific tests not found; review the exclusion list.')
        for test in tests:
            if test.id() in VENDOR_TESTS:
                setattr(test, test._testMethodName, unittest.skip('Optional MailGuard vendor source deliberately excluded')(lambda: None))
        tests.append(MissingVendorTest('test_vendor_omission_fails_closed'))
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(tests))
    return 0 if result.wasSuccessful() else 1

if __name__ == '__main__':
    raise SystemExit(main())
