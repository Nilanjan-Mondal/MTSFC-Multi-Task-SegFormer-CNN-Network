"""Optional Playwright smoke test against a running local server."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

def main():
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH","/usr/bin/chromium"),headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":1000},accept_downloads=True)
        page.on("pageerror",lambda exc:errors.append(str(exc)))
        page.goto("http://127.0.0.1:8000",wait_until="networkidle")
        page.get_by_role("heading",name="Inspect road damage.").wait_for()
        page.get_by_role("button",name="Dataset explorer",exact=True).click()
        page.get_by_role("heading",name="Dataset explorer").wait_for()
        # Query a known test image via the actual dataset browser.
        page.get_by_placeholder("Search timestamp or filename").fill("20250305_133633")
        page.wait_for_timeout(600)
        page.get_by_text("20250305_133633",exact=True).first.click()
        page.get_by_role("button",name="Run analysis",exact=True).click()
        page.get_by_role("heading",name="Inspection results").wait_for(timeout=120000)
        page.get_by_role("heading",name="Ground-truth comparison").wait_for()
        assert page.get_by_text("Absolute percentage error",exact=True).count()>=1
        assert page.get_by_text("Pixel-wise MAPE",exact=True).count()>=1
        assert "10.00" in page.locator(".stat").filter(has_text="Pixel-wise MAPE").first.inner_text()
        assert page.get_by_text("Segmentation rule",exact=True).count()==1
        page.screenshot(path="/tmp/roadcare_browser_inspection.png",full_page=True)
        with page.expect_download(timeout=60000) as download:
            page.get_by_role("button",name="Export results").click()
        target=Path("/tmp/roadcare_browser_export.zip")
        download.value.save_as(target)
        page.get_by_role("button",name="Model performance",exact=True).click()
        page.get_by_role("heading",name="Model performance").wait_for()
        page.get_by_role("button",name="Run original evaluation").wait_for()
        page.get_by_text("Per-sample results",exact=True).wait_for(timeout=30000)
        page.screenshot(path="/tmp/roadcare_browser_metrics.png",full_page=False)
        assert not errors,errors
        print("PASS: real browser dataset search, inspection, original metrics and APE, actual result ZIP export and evaluation dashboard.",flush=True)
        browser.close()
if __name__=="__main__":
    main()
