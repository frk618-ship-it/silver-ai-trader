"""用無頭瀏覽器開啟 Streamlit App，讓它保持清醒（Streamlit Community Cloud 閒置約 12 小時會休眠）。

· 已經睡著：按「Yes, get this app back up!」叫醒，等 App 載入完成。
· 醒著：開啟並停留一段時間，算一次真正的使用。
App 打不開就回傳失敗（GitHub 會寄信通知），並存下截圖方便查原因。

    python keep_awake.py [網址]
"""
from __future__ import annotations

import os
import re
import sys
import time

from playwright.sync_api import Page, sync_playwright

URL = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("APP_URL")) or "https://silver-ai.streamlit.app/"
SHOT = os.environ.get("SCREENSHOT", "keep-awake.png")
WAKE_BUTTON = re.compile(r"get this app back up|wake.*up", re.I)
READY = "白銀期貨 AI 預測"                       # App 載入完成後的標題
GATE = "白銀期貨（SI=F）即時報價"                 # 載入行情中的畫面（App 已經在跑）
NO_QUOTE = "無法取得白銀期貨即時價格"             # App 在跑，但行情來源暫時失敗
LOAD_TIMEOUT = 300                               # 喚醒加上第一次抓資料，最多等 5 分鐘
STAY = 60                                        # 載入後再停留幾秒，讓這次連線算一次使用


def frames_text(page: Page) -> str:
    out = []
    for f in page.frames:
        try:
            out.append(f.locator("body").inner_text(timeout=2000))
        except Exception:  # noqa: BLE001  (frame 還在載入或已經換頁)
            pass
    return "\n".join(out)


def click_wake(page: Page) -> bool:
    for f in page.frames:
        btn = f.get_by_role("button", name=WAKE_BUTTON)
        try:
            if btn.count() and btn.first.is_visible():
                btn.first.click()
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def main() -> int:
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        t0 = time.monotonic()
        print(f"開啟 {URL}")
        page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
        woke = False
        state = ""
        while time.monotonic() - t0 < LOAD_TIMEOUT:
            page.wait_for_timeout(5000)
            if click_wake(page):
                woke = True
                print(f"App 正在休眠，已按下喚醒（{time.monotonic() - t0:.0f} 秒）")
                continue
            text = frames_text(page)
            if READY in text:
                state = "ready"
                break
            if NO_QUOTE in text:
                state = "no-quote"
                break
            if GATE in text and not state:
                state = "loading"
                print(f"App 已啟動，正在抓行情（{time.monotonic() - t0:.0f} 秒）")
        secs = time.monotonic() - t0
        if state in ("ready", "no-quote"):
            page.wait_for_timeout(STAY * 1000)
            page.screenshot(path=SHOT)
            browser.close()
            how = "喚醒後，" if woke else "本來就醒著，"
            print(f"✅ {how}App 已載入（{secs:.0f} 秒）")
            if state == "no-quote":
                print("⚠️ App 有在執行，但目前抓不到白銀即時報價（資料來源暫時失敗，不影響保持清醒）")
            return 0
        page.screenshot(path=SHOT, full_page=True)
        print(f"❌ {secs:.0f} 秒內沒有看到 App 載入完成（截圖：{SHOT}）。頁面文字：\n{frames_text(page)[:1500]}")
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main())
