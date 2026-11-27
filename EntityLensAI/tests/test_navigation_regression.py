"""Regression tests for Streamlit safe navigation mechanisms and button callbacks."""

import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest
from app import NAV_PAGES, navigate_to

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class NavigationRegressionTests(unittest.TestCase):
    """Test safe page navigation, button callbacks, and tab switching without StreamlitWidgetAlreadyInstantiatedError."""

    def test_nav_pages_list_order(self):
        """Verify that all 7 navigation destinations exist in expected order."""
        expected_pages = [
            "Home",
            "Upload & Match",
            "Match Explorer",
            "Overview",
            "Model Insights",
            "Dataset Insights",
            "Instructions",
        ]
        self.assertEqual(NAV_PAGES, expected_pages)

    def test_navigate_to_sets_pending_navigation(self):
        """Verify navigate_to sets pending_navigation in session_state safely."""
        import streamlit as st

        navigate_to("Upload & Match")
        self.assertEqual(st.session_state.get("pending_navigation"), "Upload & Match")
        navigate_to("Instructions")
        self.assertEqual(st.session_state.get("pending_navigation"), "Instructions")

    def test_landing_page_start_matching_button(self):
        """Verify clicking Start Matching button navigates to Upload & Match without widget errors."""
        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.radio[0].value, "Home")

        # Click "Start Matching ➔" button
        at.button(key="home_start_matching_btn").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.radio[0].value, "Upload & Match")

    def test_landing_page_how_it_works_button(self):
        """Verify clicking How It Works button navigates to Instructions without widget errors."""
        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.radio[0].value, "Home")

        # Click "How It Works 💡" button
        at.button(key="home_how_it_works_btn").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.radio[0].value, "Instructions")

    def test_instructions_page_goto_upload_button(self):
        """Verify clicking Go to Upload & Match button on Instructions navigates back to Upload & Match."""
        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        # Navigate to Instructions first
        at.button(key="home_how_it_works_btn").click().run()
        self.assertEqual(at.radio[0].value, "Instructions")
        self.assertEqual(len(at.exception), 0)

        # Click "Go to Upload & Match ➔" button
        at.button(key="instructions_goto_upload_btn").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.radio[0].value, "Upload & Match")

    def test_all_pages_render_without_exception(self):
        """Verify that every tab in NAV_PAGES renders cleanly without any Streamlit exception."""
        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        for page in NAV_PAGES:
            at.radio[0].set_value(page).run()
            self.assertEqual(
                len(at.exception),
                0,
                f"Page {page} raised exceptions: {[e.message for e in at.exception]}",
            )
            self.assertEqual(at.radio[0].value, page)


if __name__ == "__main__":
    unittest.main()
