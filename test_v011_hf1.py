import ctypes
from ctypes import wintypes
import unittest
from unittest.mock import Mock
from cpu_v011 import windows_background_priority

class WindowsPriorityTests(unittest.TestCase):
    def test_pointer_width_handle(self):
        kernel=Mock()
        handle=(1 << 63)+123 if ctypes.sizeof(ctypes.c_void_p)==8 else (1 << 31)+123
        kernel.GetCurrentProcess.return_value=handle
        kernel.SetPriorityClass.return_value=1
        self.assertTrue(windows_background_priority(kernel))
        self.assertEqual(kernel.GetCurrentProcess.argtypes,[])
        self.assertIs(kernel.GetCurrentProcess.restype,wintypes.HANDLE)
        self.assertEqual(kernel.SetPriorityClass.argtypes,[wintypes.HANDLE,wintypes.DWORD])
        self.assertIs(kernel.SetPriorityClass.restype,wintypes.BOOL)
        kernel.SetPriorityClass.assert_called_once_with(handle,0x4000)
    def test_denied(self):
        kernel=Mock();kernel.SetPriorityClass.return_value=0
        self.assertFalse(windows_background_priority(kernel))
    def test_conversion_failure(self):
        kernel=Mock();kernel.SetPriorityClass.side_effect=ctypes.ArgumentError('invalid handle')
        self.assertFalse(windows_background_priority(kernel))
