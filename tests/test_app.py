"""Streamlit entry-point smoke tests; no model or embedding API is invoked."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitAppTests(unittest.TestCase):
    def test_app_renders_dashboard_without_credentials_or_papers(self) -> None:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.run(timeout=30)

        self.assertEqual(app.exception, [])
        self.assertTrue(any("Research dashboard" in block.value for block in app.markdown))
        self.assertTrue(any("Papers" in metric.label for metric in app.metric))

    def test_all_navigation_pages_render_without_exceptions(self) -> None:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.run(timeout=30)
        navigation = app.sidebar.radio[0]
        for page in (
            "Upload papers",
            "Research chat",
            "Summarize paper",
            "Compare papers",
            "Disagreement analysis",
            "Settings",
        ):
            with self.subTest(page=page):
                navigation.set_value(page).run(timeout=30)
                self.assertEqual(app.exception, [])

    def test_dashboard_shortcut_navigates_to_research_chat(self) -> None:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.run(timeout=30)
        app.button(key="dashboard_chat").click().run(timeout=30)

        self.assertEqual(app.exception, [])
        self.assertEqual(app.sidebar.radio[0].value, "Research chat")

    def test_streamlit_theme_uses_readable_light_palette(self) -> None:
        config_path = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
        configuration = config_path.read_text(encoding="utf-8")

        self.assertIn('base = "light"', configuration)
        self.assertIn('textColor = "#17233b"', configuration)


if __name__ == "__main__":
    unittest.main()
