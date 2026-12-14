import json
from pathlib import Path

import pytest

from butter import cli
from butter.config import load_project


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUTTER_CONFIG", str(tmp_path / "butter.json"))
    monkeypatch.setenv("BUTTER_DB", str(tmp_path / "butter.db"))
    return tmp_path


def test_version():
    assert cli.main(["version"]) == 0


def test_help_without_command(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "usage" in out.lower()


def test_init_creates_config(workdir: Path):
    assert cli.main(["init", "My Brand", "--domain", "mybrand.com", "--industry", "SaaS"]) == 0
    project = load_project(workdir / "butter.json")
    assert project.name == "My Brand"
    assert project.id == "my-brand"
    assert "mybrand.com" in project.brand_domains()
    assert "mock" in project.providers


def test_init_refuses_overwrite(workdir: Path, capsys):
    cli.main(["init", "A", "--domain", "a.com"])
    assert cli.main(["init", "B", "--domain", "b.com"]) == 1
    assert "already exists" in capsys.readouterr().err


def test_full_flow_init_prompt_competitor_run_report(workdir: Path, capsys):
    assert cli.main(["init", "Acme", "--domain", "acme.com", "--industry", "CRM"]) == 0
    assert cli.main(["prompt", "add", "best CRM for startups", "--intent", "commercial"]) == 0
    assert cli.main(["prompt", "add", "Acme vs Globex", "--intent", "comparative"]) == 0
    assert cli.main(["competitor", "add", "Globex", "--domain", "globex.com"]) == 0
    assert cli.main(["competitor", "add", "Initech", "--domain", "initech.com"]) == 0

    assert cli.main(["run", "--repeats", "2"]) == 0
    assert cli.main(["report"]) == 0
    assert cli.main(["status"]) == 0
    assert cli.main(["providers"]) == 0
    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    assert "REPORT" in out
    assert "visibility" in out


def test_doctor_reports_missing_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUTTER_CONFIG", str(tmp_path / "nope.json"))
    monkeypatch.setenv("BUTTER_DB", str(tmp_path / "nope.db"))
    # no config -> doctor fails with a non-zero exit
    assert cli.main(["doctor"]) == 1


def test_prompt_add_is_idempotent(workdir: Path):
    cli.main(["init", "X", "--domain", "x.com"])
    assert cli.main(["prompt", "add", "best thing"]) == 0
    assert cli.main(["prompt", "add", "best thing"]) == 1  # duplicate id


def test_run_rejects_non_positive_repeats(workdir: Path, capsys):
    """--repeats must be >= 1: a negative count used to run nothing and store a batch."""
    assert cli.main(["init", "Acme", "--domain", "acme.com"]) == 0
    assert cli.main(["prompt", "add", "best CRM for startups"]) == 0

    for bad in ("-2", "0"):
        with pytest.raises(SystemExit) as exc:
            cli.main(["run", "--repeats", bad])
        assert exc.value.code == 2

    err = capsys.readouterr().err
    assert "--repeats" in err
    assert "must be at least 1" in err

    # nothing was collected or stored
    assert cli.main(["batch", "list"]) == 0
    assert "no batches yet" in capsys.readouterr().out
