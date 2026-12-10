from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

UI = str(Path(__file__).parents[1] / "src" / "olist_agent" / "ui.py")


def test_no_password_screen_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    app = AppTest.from_file(UI).run()
    assert app.title[0].value.startswith("🛒")
    assert len(app.chat_input) == 1


def test_password_screen_blocks_until_correct(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    app = AppTest.from_file(UI).run()
    assert app.title[0].value.startswith("🔒")
    assert len(app.chat_input) == 0

    app.text_input[0].input("wrong").run()
    assert app.error[0].value == "Wrong password."
    assert len(app.chat_input) == 0

    app.text_input[0].input("s3cret").run()
    assert app.title[0].value.startswith("🛒")
    assert len(app.chat_input) == 1
