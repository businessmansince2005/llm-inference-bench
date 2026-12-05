#!/usr/bin/env python3
"""Verify live llm-inference-bench GitHub Pages deployment."""

import asyncio
from playwright.async_api import async_playwright


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context()
        page = await context.new_page()

        page_errors = []
        console_errors = []

        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on("console", lambda msg: (
            console_errors.append(f"[{msg.type}] {msg.text}")
            if msg.type == "error" else None
        ))

        url = "https://businessmansince2005.github.io/llm-inference-bench/"
        print(f"Navigating to {url}...")
        await page.goto(url, wait_until="domcontentloaded")
        await page.wait_for_timeout(3000)

        # Get all table rows
        rows = await page.locator("#resultsTable tbody tr").all()
        print(f"\n{'='*70}")
        print("LIVE DEPLOYMENT VERIFICATION")
        print(f"{'='*70}")
        print(f"Table rows found: {len(rows)}")
        print(f"Page errors: {len(page_errors)}")
        for err in page_errors:
            print(f"  PAGE ERROR: {err}")

        print(f"\nConsole errors: {len(console_errors)}")
        for err in console_errors[:10]:
            print(f"  {err}")

        # Check each row
        all_pass = True
        for i, row in enumerate(rows):
            cells = await row.locator("td").all_inner_texts()
            if len(cells) < 14:
                print(f"\nRow {i}: INSUFFICIENT CELLS ({len(cells)})")
                all_pass = False
                continue

            backend, model, quant, hardware, batch, input_len, output_len = cells[0:7]
            ttft, tpot, ttft_pctiles, tpot_pctiles, per_seq, system = cells[7:13]

            # Check for GPU placeholder cells (— in CPU-only rows)
            gpu_placeholders = cells[13:] if len(cells) > 13 else []
            has_gpu_placeholders = any("—" in c for c in gpu_placeholders)

            print(f"\n{'-'*70}")
            print(f"Row {i}: {backend} | {model} | {quant} | {hardware}")
            print(f"  Batch={batch}, Input={input_len}, Output={output_len}")
            print(f"  TTFT={ttft}, TPOT={tpot}")
            print(f"  TTFT P50/P95/P99={ttft_pctiles}")
            print(f"  TPOT P50/P95/P99={tpot_pctiles}")
            print(f"  Per-Seq={per_seq}, System={system}")
            if has_gpu_placeholders:
                print(f"  GPU placeholders found: {gpu_placeholders}")

            # Check for Best Bid style '--' in critical columns
            if per_seq == "—" or system == "—" or ttft == "—" or tpot == "—":
                print(f"  FAIL: Critical column shows '—'")
                all_pass = False

            # Verify batch values
            try:
                batch_num = int(batch.strip())
                if batch_num not in [1, 4, 8, 16, 32]:
                    print(f"  WARNING: Unexpected batch size {batch_num}")
            except ValueError:
                print(f"  FAIL: Batch size not a number: {batch}")
                all_pass = False

        # Check for "Initializing" text anywhere
        page_text = await page.text_content("body")
        if "Initializing" in page_text:
            print(f"\nFAIL: 'Initializing...' text found on page!")
            all_pass = False
        else:
            print(f"\nOK: No 'Initializing...' text on page")

        # Check charts rendered
        chart_canvas_count = await page.locator("canvas").count()
        print(f"Canvas elements found: {chart_canvas_count}")
        if chart_canvas_count < 2:
            print(f"  FAIL: Expected at least 2 canvas elements (charts)")
            all_pass = False

        # Verify concurrency cliff methodology note
        if "Concurrency Cliff" in page_text:
            print(f"OK: Concurrency cliff methodology note present")
        else:
            print(f"  FAIL: Concurrency cliff methodology note missing")
            all_pass = False

        print(f"\n{'='*70}")
        if all_pass and len(page_errors) == 0 and len(console_errors) == 0:
            print("LIVE VERIFICATION PASSED")
        else:
            print("LIVE VERIFICATION FAILED")
        print(f"{'='*70}")

        await browser.close()


asyncio.run(main())