"""Scans nearby Bluetooth LE devices and flags the ones that look like Parrot minidrones."""
import asyncio

from bleak import BleakScanner

PARROT_HINTS = ("rs_", "mambo", "swing", "travis", "maclan", "blaze", "parrot", "spider", "airborne")
PARROT_COMPANY_ID = 0x0043  # Parrot SA (Bluetooth SIG)


async def main(seconds=10):
    found = await BleakScanner.discover(timeout=seconds, return_adv=True)
    for addr, (dev, adv) in sorted(found.items(), key=lambda x: -x[1][1].rssi):
        name = adv.local_name or dev.name or ""
        parrot = PARROT_COMPANY_ID in adv.manufacturer_data or any(h in name.lower() for h in PARROT_HINTS)
        mark = "  <-- PARROT?" if parrot else ""
        print(f"{addr}  RSSI {adv.rssi:4}  {name}{mark}")


if __name__ == "__main__":
    asyncio.run(main())
