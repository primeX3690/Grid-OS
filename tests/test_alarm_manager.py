from gridos.l5_intel.alarm_manager import AlarmManager


def test_shelved_and_chattering_alarms_are_suppressed():
    manager = AlarmManager(chatter_window_s=10, chatter_limit=2)
    manager.shelve("TEMP-HIGH", 5)
    assert manager.raise_alarm("TEMP-HIGH", "TX1", "high_temperature", 1) is None
    assert manager.raise_alarm("TEMP-HIGH", "TX1", "high_temperature", 6) is not None
    manager.clear_alarm("TEMP-HIGH", 7)
    assert manager.raise_alarm("TEMP-HIGH", "TX1", "high_temperature", 8) is not None
    manager.clear_alarm("TEMP-HIGH", 9)
    assert manager.raise_alarm("TEMP-HIGH", "TX1", "high_temperature", 10) is None
    assert manager.status(10)["suppressed"] == {"shelved": 1, "chattering": 1}


def test_upstream_breaker_trip_suppresses_downstream_low_voltage():
    manager = AlarmManager()
    manager.add_downstream("CB-1", "BUS-1")
    manager.add_downstream("BUS-1", "FEEDER-1")
    root = manager.raise_alarm("CB-TRIP", "CB-1", "breaker_trip", 1, severity=1)
    assert root is not None
    assert manager.raise_alarm("LV-FEEDER", "FEEDER-1", "low_voltage", 1.1) is None
    assert "LV-FEEDER" not in manager.active
    assert manager.suppression_counts["root_cause"] == 1
    assert manager.history[-1].suppressed_by == "CB-TRIP"


def test_low_voltage_is_not_suppressed_without_active_upstream_trip():
    manager = AlarmManager()
    manager.add_downstream("CB-1", "FEEDER-1")
    assert manager.raise_alarm("LV-FEEDER", "FEEDER-1", "low_voltage", 1) is not None
