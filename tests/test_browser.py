"""Drives the real dashboard in Chromium. Set DASHBOARD_URL to test one already running."""

import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.browser
playwright_api = pytest.importorskip("playwright.sync_api")
expect = playwright_api.expect
# Each panel waits on queries to a remote database, so allow for a slow first paint.
expect.set_options(timeout=30_000)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "test-artifacts"
PORT = 8599
ACTION_TIMEOUT_MS = 60_000


def wait_for_server(url, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"{url}/_stcore/health", timeout=2)
            return
        except OSError:
            time.sleep(0.5)
    pytest.fail(f"Dashboard did not start at {url}")


@pytest.fixture(scope="module")
def base_url():
    existing = os.getenv("DASHBOARD_URL")
    if existing:
        wait_for_server(existing)
        yield existing
        return
    url = f"http://localhost:{PORT}"
    process = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", str(ROOT / "pipeline" / "dashboard.py"),
            "--server.port", str(PORT), "--server.address", "localhost",
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_server(url)
        yield url
    finally:
        process.terminate()
        process.wait(timeout=15)


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as playwright:
        instance = playwright.chromium.launch()
        yield instance
        instance.close()


@pytest.fixture()
def page(browser, base_url):
    ARTIFACTS.mkdir(exist_ok=True)
    context = browser.new_context(viewport={"width": 1400, "height": 1000})
    page = context.new_page()
    page.set_default_timeout(ACTION_TIMEOUT_MS)
    page.errors = []
    page.on("pageerror", lambda error: page.errors.append(str(error)))
    page.goto(base_url)
    expect(page.get_by_role("heading", name="Real-time bot detection")).to_be_visible()
    yield page
    context.close()


def open_tab(page, name):
    page.get_by_role("tab", name=name, exact=True).click()


def assert_no_app_errors(page):
    assert page.locator('[data-testid="stException"]').count() == 0
    assert page.errors == []


def metric(page, label):
    return page.locator('[data-testid="stMetric"]').filter(has_text=label).first


def check_contradiction(page, earlier, later):
    panel = page.get_by_role("tabpanel", name="Try it")
    panel.get_by_label("Earlier message").fill(earlier)
    panel.get_by_label("Later message").fill(later)
    panel.get_by_role("button", name="Check for contradiction").click()
    return panel


def test_live_panel_renders_all_sections(page):
    for label in ("Processed", "Bots", "Humans", "Degraded", "Rows/sec"):
        expect(metric(page, label)).to_be_visible()
    expect(page.get_by_text("Running metrics against the true labels")).to_be_visible()
    expect(page.get_by_text("Confusion matrix (all accounts)")).to_be_visible()
    page.wait_for_timeout(1500)
    assert_no_app_errors(page)
    page.screenshot(path=ARTIFACTS / "live.png", full_page=True)


def test_every_tab_opens_without_errors(page):
    for name in ("Account drill-down", "Conversations", "Try it", "Offline evaluation", "Live"):
        open_tab(page, name)
        expect(page.get_by_role("tab", name=name, exact=True)).to_have_attribute("aria-selected", "true")
        page.wait_for_timeout(500)
        assert_no_app_errors(page)


def test_conversations_are_labelled_demo_pairing(page):
    open_tab(page, "Conversations")
    panel = page.get_by_role("tabpanel", name="Conversations")
    expect(panel.get_by_text("DECODE dialogue (demo pairing)", exact=False).first).to_be_visible()
    expect(panel.get_by_text("Inspect a conversation")).to_be_visible()
    expect(panel.locator('[data-testid="stDataFrame"]').first).to_be_visible()
    page.wait_for_timeout(1500)
    page.screenshot(path=ARTIFACTS / "conversations.png", full_page=True)
    assert_no_app_errors(page)


def test_try_it_runs_the_real_model(page):
    open_tab(page, "Try it")
    panel = check_contradiction(page, "I have never been outside my home town.", "I lived in Paris for ten years.")
    result = panel.locator('[data-testid="stMetric"]').filter(has_text="Contradiction probability")
    expect(result).to_be_visible(timeout=120_000)
    value = float(re.search(r"\d\.\d{3}", result.inner_text()).group())
    assert 0.0 <= value <= 1.0
    page.screenshot(path=ARTIFACTS / "try_it.png", full_page=True)
    assert_no_app_errors(page)


def test_try_it_refuses_empty_input(page):
    open_tab(page, "Try it")
    panel = page.get_by_role("tabpanel", name="Try it")
    panel.get_by_role("button", name="Check for contradiction").click()
    expect(panel.get_by_text("Please enter both messages.")).to_be_visible()


def test_auto_refresh_does_not_disturb_the_presenter(page):
    open_tab(page, "Try it")
    panel = check_contradiction(page, "I am a vegetarian.", "My favourite food is steak.")
    expect(panel.locator('[data-testid="stMetric"]').filter(has_text="Contradiction probability")).to_be_visible(timeout=120_000)

    earlier = panel.get_by_label("Earlier message")
    earlier.fill("Half-typed text that must survive")
    page.wait_for_timeout(7_000)

    expect(page.get_by_role("tab", name="Try it", exact=True)).to_have_attribute("aria-selected", "true")
    expect(earlier).to_have_value("Half-typed text that must survive")
    expect(panel.locator('[data-testid="stMetric"]').filter(has_text="Contradiction probability")).to_be_visible()


@pytest.mark.parametrize("value", ["not-an-id", "'; DROP TABLE accounts; --", "<img src=x onerror=alert(1)>"])
def test_drilldown_rejects_bad_ids_safely(page, value):
    open_tab(page, "Account drill-down")
    panel = page.get_by_role("tabpanel", name="Account drill-down")
    field = panel.get_by_label("Account id")
    field.fill(value)
    field.press("Enter")
    expect(panel.get_by_text("not a valid account id")).to_be_visible()
    assert page.locator("img[src='x']").count() == 0
    assert_no_app_errors(page)


def test_drilldown_shows_a_replayed_account(page):
    sys.path.insert(0, str(ROOT))
    from db import repository

    recent = repository.get_recent_detections(1)
    if not recent:
        pytest.skip("No replayed accounts in the database")
    open_tab(page, "Account drill-down")
    panel = page.get_by_role("tabpanel", name="Account drill-down")
    field = panel.get_by_label("Account id")
    field.fill(f"u{recent[0]['account_id']}")
    field.press("Enter")
    expect(panel.locator('[data-testid="stMetric"]').filter(has_text="Verdict")).to_be_visible()
    expect(panel.get_by_text("Rule:")).to_be_visible()
    expect(panel.get_by_text("Detection history")).to_be_visible()
    page.screenshot(path=ARTIFACTS / "drilldown.png", full_page=True)
    assert_no_app_errors(page)


def test_offline_results_show_images_and_batch_metrics(page):
    open_tab(page, "Offline evaluation")
    panel = page.get_by_role("tabpanel", name="Offline evaluation")
    expect(panel.get_by_text("Full test set")).to_be_visible()
    image = panel.locator("img").first
    expect(image).to_be_visible()
    assert image.evaluate("element => element.naturalWidth") > 0
    page.screenshot(path=ARTIFACTS / "offline.png", full_page=True)
    assert_no_app_errors(page)


def test_phone_width_page_has_no_errors(browser, base_url):
    context = browser.new_context(viewport={"width": 400, "height": 800})
    page = context.new_page()
    page.goto(base_url)
    expect(page.get_by_role("heading", name="Real-time bot detection")).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.locator('[data-testid="stException"]').count() == 0
    page.screenshot(path=ARTIFACTS / "phone.png")
    context.close()
