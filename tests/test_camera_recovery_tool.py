"""The camera recovery tool against a fake core that stays stuck until a chosen step."""

from microscope_command_server.diagnostics import camera_recovery as tool


class FakeVector:
    """A Java-style vector: indexable through get/size, not iterable."""

    def __init__(self, items):
        self._items = list(items)

    def size(self):
        return len(self._items)

    def get(self, i):
        return self._items[i]

    __iter__ = None


class FakeCore:
    """Exposure stays at ``stuck_ms`` until the event named ``cure`` happens."""

    def __init__(self, cure=None, stuck_ms=9.99771):
        self.cure = cure
        self.stuck = cure is not None
        self.stuck_ms = stuck_ms
        self.exposure = stuck_ms if self.stuck else 118.4
        self.props = {"Binning": "1x1", "TRIGGER SOURCE": "INTERNAL", "CameraName": "C11440"}
        self.read_only = {"CameraName"}
        self.loaded = True
        self.events = []

    def _event(self, name):
        self.events.append(name)
        if name == self.cure:
            self.stuck = False

    def get_camera_device(self):
        return "Flash4"

    def set_exposure(self, ms):
        self._event("set_exposure")
        if not self.stuck:
            self.exposure = ms

    def get_exposure(self):
        return self.exposure

    def wait_for_device(self, label):
        pass

    def snap_image(self):
        if not self.loaded:
            raise RuntimeError("no camera")

    def get_image(self):
        return [self.exposure] * 4

    def is_sequence_running(self):
        return False

    def stop_sequence_acquisition(self):
        self._event("stop_sequence")

    def get_device_property_names(self, label):
        return FakeVector(self.props)

    def is_property_read_only(self, label, name):
        return name in self.read_only

    def is_property_pre_init(self, label, name):
        return False

    def get_property(self, label, name):
        return self.props[name]

    def set_property(self, label, name, value):
        self._event("set_property")
        self.props[name] = value

    def get_device_library(self, label):
        return "HamamatsuHam"

    def get_device_name(self, label):
        return "HamamatsuHam_DCAM"

    def unload_device(self, label):
        self.loaded = False
        self._event("unload_device")

    def load_device(self, label, library, name):
        self._event("load_device")

    def initialize_device(self, label):
        self.loaded = True
        self._event("initialize_device")

    def set_camera_device(self, label):
        self._event("set_camera_device")

    def unload_all_devices(self):
        self._event("unload_all_devices")

    def load_system_configuration(self, cfg):
        self.loaded = True
        self._event("load_system_configuration")


def test_healthy_camera_is_left_alone():
    core = FakeCore()
    report = tool.run(core)
    assert report.healthy_at_start
    assert report.recovered_by is None
    assert "unload_device" not in core.events
    assert core.exposure == 118.4, "the exposure in use before the check is put back"


def test_stuck_exposure_is_detected():
    core = FakeCore(cure="never")
    report = tool.run(core)
    assert not report.healthy_at_start
    assert report.recovered_by is None
    assert any("NOT RECOVERED" in line for line in report.lines)
    assert any("read back 9.9977 ms" in line and "NOT APPLIED" in line for line in report.lines)


def test_stops_at_the_first_step_that_restores_the_camera():
    core = FakeCore(cure="set_property")
    report = tool.run(core)
    assert report.recovered_by.startswith("2.")
    assert "unload_device" not in core.events, "no heavier step after the camera is back"


def test_reloading_the_device_is_tried_when_milder_steps_fail():
    core = FakeCore(cure="initialize_device")
    report = tool.run(core)
    assert report.recovered_by.startswith("3.")
    assert core.events.index("unload_device") < core.events.index("load_device")
    assert core.events.index("load_device") < core.events.index("initialize_device")
    assert core.props["Binning"] == "1x1"


def test_full_reload_runs_only_when_a_configuration_is_given():
    stuck = FakeCore(cure="load_system_configuration")
    assert tool.run(stuck).recovered_by is None
    assert "load_system_configuration" not in stuck.events

    core = FakeCore(cure="load_system_configuration")
    report = tool.run(core, full_reload_cfg="C:/mm/scope.cfg")
    assert report.recovered_by.startswith("4.")


def test_force_rehearses_every_step_on_a_healthy_camera():
    core = FakeCore()
    report = tool.run(core, force=True)
    assert report.healthy_at_start
    assert "initialize_device" in core.events
