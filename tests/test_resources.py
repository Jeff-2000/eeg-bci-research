import os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch,Mock
import subprocess,stat,signal
from eeg_bci import resources
class ResourceTests(unittest.TestCase):
    def test_mac_power_cannot_be_overridden(self):
        with patch.object(resources.sys,'platform','darwin'),patch.object(resources.subprocess,'run',return_value=Mock(stdout="Now drawing from 'Battery Power'")),patch.dict(os.environ,{'EEG_AUDIT_POWER_ATTESTATION':'mains-confirmed'}):
            self.assertFalse(resources.power_connected())
    def test_linux_requires_online_mains_or_operator_attestation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch.dict(os.environ,{},clear=True):self.assertFalse(resources._linux_power_connected(root))
            with patch.dict(os.environ,{'EEG_AUDIT_POWER_ATTESTATION':'mains-confirmed'}):self.assertTrue(resources._linux_power_connected(root))
            battery=root/'BAT0';battery.mkdir();(battery/'type').write_text('Battery')
            with patch.dict(os.environ,{'EEG_AUDIT_POWER_ATTESTATION':'mains-confirmed'}):self.assertFalse(resources._linux_power_connected(root))
            mains=root/'AC';mains.mkdir();(mains/'type').write_text('Mains');(mains/'online').write_text('1')
            self.assertTrue(resources._linux_power_connected(root))
    def test_training_lock_serializes_jobs(self):
        with tempfile.TemporaryDirectory() as d,patch.object(resources,'ROOT',Path(d)),patch.object(resources,'power_connected',return_value=True):
            first=resources.acquire_training_lock()
            try:
                with self.assertRaises(RuntimeError):resources.acquire_training_lock()
            finally:first.close()
            second=resources.acquire_training_lock();second.close()


class MonitoringFailureTests(unittest.TestCase):
    def test_decimal_user_disk_cap_is_not_gib_cap(self):
        with patch.object(resources,'power_connected',return_value=True),patch.object(resources,'managed_bytes',return_value=10_100_000_000):
            with self.assertRaisesRegex(RuntimeError,'10 GB managed-data/artifact budget exceeded'):
                resources.wait_guarded(self.process(),30)

    def test_interrupt_centrally_reaps_legacy_child_and_propagates(self):
        for interrupt in (KeyboardInterrupt('cancel'),SystemExit(7)):
            with self.subTest(interrupt=type(interrupt).__name__):
                child=Mock(pid=12345);child.poll.return_value=None
                with patch.object(resources,'_wait_guarded',side_effect=interrupt),patch.object(resources.os,'killpg') as kill:
                    with self.assertRaises(type(interrupt)) as caught:resources.wait_guarded(child,30)
                self.assertIs(caught.exception,interrupt)
                kill.assert_called_once_with(12345,signal.SIGTERM);child.wait.assert_called_once_with(timeout=5)

    def test_central_interrupt_cleanup_escalates_and_is_idempotent(self):
        child=Mock(pid=23456);child.poll.return_value=None
        child.wait.side_effect=[subprocess.TimeoutExpired('fixture',5),0]
        with patch.object(resources,'_wait_guarded',side_effect=KeyboardInterrupt()),patch.object(resources.os,'killpg') as kill:
            with self.assertRaises(KeyboardInterrupt):resources.wait_guarded(child,30)
            self.assertEqual([c.args for c in kill.call_args_list],[(23456,signal.SIGTERM),(23456,signal.SIGKILL)])
            child.poll.return_value=0;child.wait.side_effect=None
            resources.terminate_process_group(child)
            self.assertEqual(kill.call_count,2)

    def test_ordinary_violations_leave_kill_to_legacy_parent(self):
        for violation in (RuntimeError('resource'),TimeoutError('deadline'),ValueError('monitor')):
            with patch.object(resources,'_wait_guarded',side_effect=violation),patch.object(resources,'terminate_process_group') as stop:
                with self.assertRaises((RuntimeError,TimeoutError)):resources.wait_guarded(Mock(),30)
                stop.assert_not_called()

    def process(self):
        process=Mock();process.poll.return_value=None
        return process

    def test_monitor_power_command_failure_normalized(self):
        with patch.object(resources,'power_connected',side_effect=subprocess.CalledProcessError(1,['pmset'])):
            with self.assertRaisesRegex(RuntimeError,'Resource monitoring failed: CalledProcessError'):
                resources.wait_guarded(self.process(),30)

    def test_permission_error_not_silently_skipped(self):
        with patch.object(resources,'power_connected',return_value=True),patch.object(resources,'managed_bytes',side_effect=PermissionError('unreadable managed directory')):
            with self.assertRaisesRegex(RuntimeError,'Resource monitoring failed: PermissionError'):
                resources.wait_guarded(self.process(),30)

    def test_vanished_entries_only_are_ignored(self):
        vanished=Mock();vanished.stat.side_effect=FileNotFoundError('atomic rename')
        regular=Mock();regular.stat.return_value=Mock(st_mode=stat.S_IFREG,st_size=7)
        symlink=Mock();symlink.stat.return_value=Mock(st_mode=stat.S_IFLNK,st_size=900)
        with patch.object(Path,'rglob',return_value=iter([vanished,regular,symlink])):
            self.assertEqual(resources.managed_bytes(),7)
        forbidden=Mock();forbidden.stat.side_effect=PermissionError('persistent denial')
        with patch.object(Path,'rglob',return_value=iter([forbidden])):
            with self.assertRaises(PermissionError):resources.managed_bytes()

    def test_malformed_ps_fails_closed(self):
        with patch.object(resources,'power_connected',return_value=True),patch.object(resources,'managed_bytes',return_value=0),patch.object(resources.shutil,'disk_usage',return_value=Mock(free=20*2**30)),patch.object(resources.subprocess,'run',return_value=Mock(stdout='not-a-number 3')):
            with self.assertRaisesRegex(RuntimeError,'Resource monitoring failed: ValueError'):
                resources.wait_guarded(self.process(),30)

    def test_resource_violation_and_timeout_are_preserved(self):
        with patch.object(resources,'power_connected',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'External power disconnected'):
                resources.wait_guarded(self.process(),30)
        with self.assertRaises(TimeoutError):resources.wait_guarded(self.process(),-1)
