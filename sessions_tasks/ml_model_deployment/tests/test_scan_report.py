"""Проверка безопасного вывода результатов сканирования образов."""

import pytest

from ..ci.scan_report import summarize


def test_scan_details(capsys: pytest.CaptureFixture) -> None:
    """
    Проверяет путь к пакету и отсутствие значения секрета в журнале.

    Аргументы:
        - capsys: перехват вывода pytest

    Возвращает:
        - None
    """

    issue = {
        "Severity": "HIGH",
        "VulnerabilityID": "example",
        "PkgName": "msgpack",
        "InstalledVersion": "1.1.2",
        "PkgPath": "pip/_vendor/vendor.txt",
    }
    result = {
        "Type": "python-pkg",
        "Target": "Python",
        "Vulnerabilities": [issue],
        "Secrets": [{"RuleID": "example", "Match": "private-value"}],
    }

    assert summarize({"Results": [result]}) == 2
    output = capsys.readouterr().out
    assert issue["PkgPath"] in output
    assert "private-value" not in output


def test_clean_scan() -> None:
    """
    Проверяет результат для образа без находок.

    Возвращает:
        - None
    """

    assert summarize({"Results": [{"Type": "python-pkg"}]}) == 0


def test_missing_scan() -> None:
    """
    Не позволяет принять пустой отчет за успешное сканирование.

    Возвращает:
        - None
    """

    with pytest.raises(ValueError):
        summarize({"Results": []})
