# TouchDesigner Execute DAT: launch the STT -> OSC server with the project.
#
# Setup:
#   1. Add an Execute DAT to your .toe and paste this whole file into it (or point
#      the DAT's File parameter at this file).
#   2. On the Execute DAT's parameter page, turn ON "Start" and "Exit".
#   3. Check the paths below match this PC.
#
# The server launches when the project opens and is killed when TouchDesigner
# exits. You can also control it by hand from a Textport or another script:
#   op('stt_launcher').module.start_server()
#   op('stt_launcher').module.stop_server()
#   op('stt_launcher').module.restart_server()
#   op('stt_launcher').module.is_running()
# (replace 'stt_launcher' with whatever you named this DAT)

import os
import subprocess
import sys

# ---- settings -----------------------------------------------------------------

PROJECT_DIR = r'C:\Users\Jesse\Documents\win_stt2osc'
PYTHON_EXE = os.path.join(PROJECT_DIR, '.venv', 'Scripts', 'python.exe')
MAIN_PY = os.path.join(PROJECT_DIR, 'main.py')

# Extra arguments for main.py, e.g. ['--test'], ['--test', r'test_audio\test_8ch.wav'],
# ['--test', '--mute', '6', '7']
# or ['--config', r'D:\RoomsWithinRooms\stt_config.yaml']. Relative paths are
# resolved against PROJECT_DIR.
EXTRA_ARGS = []

# True: open a console window showing the server's live log (closing that window
#       stops the server).
# False: run hidden, writing the log to stt_server.log in PROJECT_DIR.
SHOW_CONSOLE = True

# -------------------------------------------------------------------------------

PID_FILE = os.path.join(PROJECT_DIR, '.stt_server.pid')
LOG_FILE = os.path.join(PROJECT_DIR, 'stt_server.log')

# The process handle is kept on `sys` rather than as a module global, so it
# survives this DAT being edited/recompiled, and never gets pickled into the .toe.
_KEY = '_stt2osc_proc'


def _proc():
	return getattr(sys, _KEY, None)


def is_running():
	p = _proc()
	return p is not None and p.poll() is None


def _kill_tree(pid):
	# The venv's python.exe is a small launcher that starts the real interpreter as
	# a child process, so kill the whole tree (/T). Only kill python.exe processes,
	# in case a stale PID has since been reused by something else.
	subprocess.run(
		['taskkill', '/F', '/T', '/PID', str(pid), '/FI', 'IMAGENAME eq python.exe'],
		stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
		creationflags=subprocess.CREATE_NO_WINDOW,
	)


def _kill_stale():
	# Kill a server left behind by a previous TouchDesigner session that crashed
	# or was force-closed (onExit never ran), so we don't end up with two servers.
	try:
		with open(PID_FILE) as f:
			pid = int(f.read().strip())
	except (OSError, ValueError):
		return
	print('[stt] killing leftover server from previous session (pid {})'.format(pid))
	_kill_tree(pid)
	_remove_pid_file()


def _remove_pid_file():
	try:
		os.remove(PID_FILE)
	except OSError:
		pass


def start_server():
	if is_running():
		print('[stt] server already running (pid {})'.format(_proc().pid))
		return
	for path in (PYTHON_EXE, MAIN_PY):
		if not os.path.exists(path):
			print('[stt] ERROR: not found: {}'.format(path))
			return

	_kill_stale()

	# Don't leak TouchDesigner's own Python environment into the venv's interpreter.
	env = os.environ.copy()
	for var in ('PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP'):
		env.pop(var, None)
	env['PYTHONUNBUFFERED'] = '1'

	cmd = [PYTHON_EXE, MAIN_PY] + list(EXTRA_ARGS)
	kwargs = dict(cwd=PROJECT_DIR, env=env)
	if SHOW_CONSOLE:
		kwargs['creationflags'] = subprocess.CREATE_NEW_CONSOLE
	else:
		log = open(LOG_FILE, 'w', encoding='utf-8')
		kwargs.update(
			creationflags=subprocess.CREATE_NO_WINDOW,
			stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
		)

	p = subprocess.Popen(cmd, **kwargs)
	setattr(sys, _KEY, p)
	with open(PID_FILE, 'w') as f:
		f.write(str(p.pid))
	print('[stt] started server (pid {}): {}'.format(p.pid, ' '.join(cmd)))


def stop_server():
	p = _proc()
	if p is not None and p.poll() is None:
		print('[stt] stopping server (pid {})'.format(p.pid))
		_kill_tree(p.pid)
		try:
			p.wait(timeout=5)
		except subprocess.TimeoutExpired:
			print('[stt] WARNING: server did not exit')
	setattr(sys, _KEY, None)
	_remove_pid_file()


def restart_server():
	stop_server()
	start_server()


# ---- Execute DAT callbacks ------------------------------------------------------

def onStart():
	start_server()
	return


def onExit():
	stop_server()
	return
