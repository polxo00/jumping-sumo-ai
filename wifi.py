"""
Windows WiFi helpers to join the drone's network automatically.

- scan():           asks Windows to look for networks again (the drone shows up sooner)
- current_ssid():   network the PC is connected to right now
- drone_ssids():    visible networks that look like a Parrot ground drone
- connect_drone():  finds the drone and connects (creates the profile if needed); returns the SSID or None
- reconnect(ssid):  goes back to a known network (e.g. the home WiFi on exit)
"""
import ctypes
import os
import re
import subprocess
import tempfile
import time
from ctypes import wintypes
from xml.sax.saxutils import escape

DRONE_PREFIXES = ("JumpingSumo", "JS_", "Race_", "Night_", "JumpingRace", "JumpingNight")


def _netsh(*args):
    r = subprocess.run(["netsh", "wlan", *args], capture_output=True, text=True,
                       encoding="cp850", errors="replace", creationflags=0x08000000)  # no console window
    return r.stdout


def is_drone(ssid):
    return bool(ssid) and ssid.startswith(DRONE_PREFIXES)


# ---------------------------------------------------------------- scan (Windows WLAN API)
class _GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8)]


class _IFACE(ctypes.Structure):
    _fields_ = [("InterfaceGuid", _GUID), ("strInterfaceDescription", ctypes.c_wchar * 256),
                ("isState", ctypes.c_uint)]


class _IFACE_LIST(ctypes.Structure):
    _fields_ = [("dwNumberOfItems", wintypes.DWORD), ("dwIndex", wintypes.DWORD), ("InterfaceInfo", _IFACE * 1)]


def scan():
    """Triggers a network scan. Results show up 2-4 s later."""
    try:
        api = ctypes.windll.wlanapi
        h, ver = wintypes.HANDLE(), wintypes.DWORD()
        if api.WlanOpenHandle(2, None, ctypes.byref(ver), ctypes.byref(h)):
            return
        plist = ctypes.POINTER(_IFACE_LIST)()
        try:
            if api.WlanEnumInterfaces(h, None, ctypes.byref(plist)) == 0:
                n = plist.contents.dwNumberOfItems
                arr = ctypes.cast(ctypes.byref(plist.contents.InterfaceInfo), ctypes.POINTER(_IFACE * n)).contents
                for iface in arr:
                    api.WlanScan(h, ctypes.byref(iface.InterfaceGuid), None, None, None)
                api.WlanFreeMemory(plist)
        finally:
            api.WlanCloseHandle(h, None)
    except Exception:
        pass


# ---------------------------------------------------------------- queries
def current_ssid():
    for line in _netsh("show", "interfaces").splitlines():
        m = re.match(r"^\s*SSID\s*:\s*(.+?)\s*$", line)
        if m:
            return m.group(1)
    return None


def visible_ssids():
    out = []
    for line in _netsh("show", "networks").splitlines():
        m = re.match(r"^\s*SSID\s+\d+\s*:\s*(.*?)\s*$", line)
        if m and m.group(1):
            out.append(m.group(1))
    return out


def drone_ssids():
    return [s for s in visible_ssids() if is_drone(s)]


def has_profile(ssid):
    return any(re.search(r":\s*" + re.escape(ssid) + r"\s*$", l) for l in _netsh("show", "profiles").splitlines())


def ensure_profile(ssid):
    """Parrot drones use an open network: create a profile without password if missing."""
    if has_profile(ssid):
        return
    name = escape(ssid)
    xml = f"""<?xml version="1.0"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">
  <name>{name}</name>
  <SSIDConfig><SSID><name>{name}</name></SSID></SSIDConfig>
  <connectionType>ESS</connectionType>
  <connectionMode>manual</connectionMode>
  <MSM><security><authEncryption><authentication>open</authentication><encryption>none</encryption>
  <useOneX>false</useOneX></authEncryption></security></MSM>
</WLANProfile>"""
    fd, path = tempfile.mkstemp(suffix=".xml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(xml)
        _netsh("add", "profile", f"filename={path}", "user=current")
    finally:
        os.remove(path)


def _wait_for(ssid, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if current_ssid() == ssid:
            return True
        time.sleep(0.5)
    return False


# ---------------------------------------------------------------- actions
def connect(ssid, timeout=15):
    _netsh("connect", f"name={ssid}", f"ssid={ssid}")
    return _wait_for(ssid, timeout)


def connect_drone(log=print):
    """One attempt: scan, look for the drone and connect. Returns the SSID or None."""
    cur = current_ssid()
    if is_drone(cur):
        return cur
    scan()
    time.sleep(3)
    found = drone_ssids()
    if not found:
        return None
    ssid = found[0]
    log(f"Drone found ({ssid}), connecting the WiFi...")
    ensure_profile(ssid)
    if connect(ssid):
        log(f"WiFi connected to {ssid}")
        time.sleep(1.5)  # give the drone time to hand out an IP address
        return ssid
    log(f"Could not connect to {ssid}, retrying")
    return None


def reconnect(ssid, timeout=15):
    if ssid and current_ssid() != ssid:
        return connect(ssid, timeout)
    return True
