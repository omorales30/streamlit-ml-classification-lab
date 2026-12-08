from streamlit.testing.v1 import AppTest


def test_synthetic_lab_starts_and_trains():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    app.sidebar.button[0].click().run(timeout=60)
    assert not app.exception
    assert len(app.dataframe) >= 1


def test_portuguese_interface():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.sidebar.selectbox[0].select("Português").run()
    assert not app.exception
    assert "Laboratório" in app.title[0].value
