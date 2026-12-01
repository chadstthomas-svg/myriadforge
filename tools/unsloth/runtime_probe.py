"""Report the OpenVINO runtime and attached MYRIAD devices for one isolated lane."""
import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("ncs1", "ncs2"):
        raise SystemExit("usage: runtime_probe.py ncs1|ncs2 TOOLCHAIN")
    lane, toolchain = sys.argv[1], Path(sys.argv[2]).resolve()
    try:
        if lane == "ncs1":
            sys.path.insert(0, str(toolchain))
            import ncs1_paths
            ncs1_paths.setup()
            from openvino.inference_engine import IECore, get_version
            core = IECore()
        else:
            from openvino.runtime import Core, get_version
            core = Core()
        devices = list(core.available_devices)
        myriad = [name for name in devices if name.split(".", 1)[0] == "MYRIAD"]
        result = {
            "lane": lane,
            "status": "ready" if myriad else "device_not_detected",
            "runtime": get_version(),
            "available_devices": devices,
            "myriad_devices": myriad,
        }
        if lane == "ncs1":
            result["device_names"] = {}
            for name in myriad:
                try:
                    result["device_names"][name] = core.get_metric(name, "FULL_DEVICE_NAME")
                except Exception:
                    result["device_names"][name] = None
        elif myriad:
            try:
                result["device_name"] = core.get_property(myriad[0], "FULL_DEVICE_NAME")
            except Exception:
                result["device_name"] = None
        print(json.dumps(result))
        return 0
    except Exception as error:
        print(json.dumps({
            "lane": lane,
            "status": "runtime_error",
            "error": "%s: %s" % (type(error).__name__, str(error)),
        }))
        return 2


if __name__ == "__main__":
    sys.exit(main())
