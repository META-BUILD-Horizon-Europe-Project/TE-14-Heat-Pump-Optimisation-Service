import json
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import actuator, mpc

FUTURE = "2099-01-01T00:00:00+00:00"


class Response:
    status_code = 204
    def raise_for_status(self): pass


class Client:
    base_url, auth, timeout = "http://pilot", None, 1
    def __init__(self, unit_state):
        self.posts, self.unit, self.session = [], unit_state, self
    def get_json(self, path):
        if path == "/devices/heatpump/data/":
            return {"heatpump_devices": [{"id": 3, "model_id": "gw-abcdef123456", "token": "secret"}]}
        assert path.endswith("/setup/status/")
        return self.unit
    def post(self, url, **kw):
        self.posts.append(url)
        return Response()


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(mpc, "ROOT", tmp_path)
    monkeypatch.setenv("ACTUATOR_MODE", "live")
    monkeypatch.delenv("ACTUATOR_GATEWAYS", raising=False)
    def plan(on, supply, status="forecast", valid=FUTURE):
        (tmp_path/"hp3.json").write_text(json.dumps(dict(heatpump_id=3, valid_until=valid, summary=dict(status=status),
                                                         next_action=dict(on=on, supply_c=supply))))
    return plan


def test_decide_sends_only_changes_and_sets_temperature_before_on():
    assert actuator.decide(dict(on=True, supply_c=36), None) == [("temperature", "/temp/36/mode/heating"), ("status", "/status/on")]
    assert actuator.decide(dict(on=True, supply_c=36), dict(on=True, supply_c=36)) == []
    assert actuator.decide(dict(on=True, supply_c=37), dict(on=True, supply_c=36)) == [("temperature", "/temp/37/mode/heating")]
    assert actuator.decide(dict(on=False, supply_c=None), dict(on=True, supply_c=36)) == [("status", "/status/off")]
    assert actuator.decide(dict(on=False, supply_c=None), dict(on=False)) == []


def test_dry_run_never_posts_and_tracks_simulated_state(env):
    env(False, None)
    client = Client({})
    first = actuator.run(3, dry_run=True, client=client)
    assert first["mode"] == "dry_run" and [c["sent"] for c in first["calls"]] == [False]
    assert first["gateway"] == "…123456" and not client.posts
    assert actuator.run(3, dry_run=True, client=client)["calls"] == []
    assert actuator.load_state(3, "live") is None


def test_live_requires_mode_and_flag(env, monkeypatch):
    env(False, None)
    client = Client({"status": "off"})
    assert actuator.run(3, dry_run=False, client=client)["mode"] == "live" and len(client.posts) == 1
    monkeypatch.setenv("ACTUATOR_MODE", "dry_run")
    client = Client({})
    assert actuator.run(3, dry_run=False, client=client)["mode"] == "dry_run" and not client.posts


def test_live_verifies_and_backs_off_when_unit_disagrees(env):
    env(True, 36)
    wrong = Client({"status": "off", "leavingWaterTemperature": 30})
    report = actuator.run(3, dry_run=False, client=wrong)
    assert report["decision"] == "unverified" and report["verified"] is False and len(wrong.posts) == 2
    assert actuator.load_state(3, "live").get("on") is None
    assert "backing off" in actuator.run(3, dry_run=False, client=wrong)["reason"] and len(wrong.posts) == 2
    state = actuator.load_state(3, "live")
    state["retry_after"] = "2000-01-01T00:00:00+00:00"
    actuator.save_state(3, "live", state)
    right = Client({"status": "on", "leavingWaterTemperature": 36})
    assert actuator.run(3, dry_run=False, client=right)["verified"] is True
    assert actuator.load_state(3, "live")["on"] is True


def test_blocks_hp2_and_experimental_but_restores_unit_that_was_left_off(env):
    env(True, 36, status="experimental")
    client = Client({})
    report = actuator.run(3, dry_run=False, client=client)
    assert report["decision"] == "noop" and "experimental" in report["reason"] and not client.posts
    actuator.save_state(3, "live", dict(on=False))
    report = actuator.run(3, dry_run=False, client=Client({"status": "on"}))
    assert report["decision"] == "failsafe" and report["calls"][0]["request"].endswith("/status/on")
    env(True, 36, valid="2000-01-01T00:00:00+00:00")
    actuator.save_state(3, "live", dict(on=False))
    assert actuator.run(3, dry_run=False, client=Client({"status": "on"}))["decision"] == "failsafe"


def test_daily_budget_blocks_live_commands(env, monkeypatch):
    env(False, None)
    monkeypatch.setenv("ACTUATOR_MAX_CALLS_PER_DAY", "1")
    client = Client({})
    assert actuator.run(3, dry_run=False, client=client)["decision"] == "blocked" and not client.posts


def test_actuator_endpoints_require_key_and_default_to_dry_run(env, monkeypatch):
    from src.api.main import app
    monkeypatch.setenv("MPC_API_KEY", "test")
    env(False, None)
    http, headers = TestClient(app), {"X-MPC-Key": "test"}
    assert http.post("/actuator/3/run").status_code == 401
    assert http.get("/actuator/3/status").status_code == 401
    assert http.post("/actuator/1/run", headers=headers).status_code == 400
    monkeypatch.setattr(actuator, "run", lambda hp, dry_run: dict(heatpump_id=hp, dry_run=dry_run))
    assert http.post("/actuator/3/run", headers=headers).json()["dry_run"] is True
    assert http.post("/actuator/3/run?dry_run=false", headers=headers).json()["dry_run"] is False
    assert http.get("/actuator/3/status", headers=headers).json()["configured_mode"] == "live"


@pytest.mark.parametrize("value", [None, "bad", "nan", float("inf"), 35.4])
def test_bad_temperature_cannot_verify(value):
    client = Client({"status": "on", "leavingWaterTemperature": value})
    assert not actuator.verify(client, "gw", dict(on=True, supply_c=36))
    assert not actuator.verify(Client({"status": "on"}), "gw", dict(on=True, supply_c=36))


def test_uncertain_off_is_counted_and_recovered(env, monkeypatch):
    env(False, None)
    client = Client({})
    def timeout(*args, **kwargs):
        raise actuator.requests.Timeout("private-gateway")
    monkeypatch.setattr(client, "post", timeout)
    result = actuator.run(3, False, client)
    assert result["decision"] == "error" and "private-gateway" not in str(result)
    state = actuator.load_state(3, "live")
    assert state["calls"] == 1 and state["pending_off"]
    state.pop("retry_after")
    actuator.save_state(3, "live", state)
    env(False, None, valid="2000-01-01T00:00:00Z")
    assert actuator.run(3, False, Client({"status":"on"}))["verified"]


def test_reject_out_of_bounds_plan(env):
    env(True, 99)
    client = Client({})
    assert actuator.run(3, False, client)["decision"] == "noop" and not client.posts
