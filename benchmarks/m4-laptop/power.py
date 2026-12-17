"""Read Windows power state for an explicitly labeled AC or battery trial."""
import ctypes
import json
import os

if os.name != 'nt':
    raise SystemExit('This qualification helper requires Windows')

class Status(ctypes.Structure):
    _fields_ = [('ACLineStatus', ctypes.c_ubyte), ('BatteryFlag', ctypes.c_ubyte),
                ('BatteryLifePercent', ctypes.c_ubyte), ('SystemStatusFlag', ctypes.c_ubyte),
                ('BatteryLifeTime', ctypes.c_uint32), ('BatteryFullLifeTime', ctypes.c_uint32)]

state = Status()
get_status = ctypes.WinDLL('kernel32', use_last_error=True).GetSystemPowerStatus
get_status.argtypes = [ctypes.POINTER(Status)]
get_status.restype = ctypes.c_int
if not get_status(ctypes.byref(state)):
    raise ctypes.WinError(ctypes.get_last_error())
print(json.dumps({name: getattr(state, name) for name, _ in Status._fields_}))
