"""Verify the published local HTML without access to the network. Requires Playwright and Chromium."""
from pathlib import Path
import argparse, json
from playwright.sync_api import sync_playwright


def main(path, chrome, previews):
    url=Path(path).resolve().as_uri()
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,executable_path=chrome)
        for width,height in ((1440,930),(390,844)):
            page=browser.new_page(viewport={'width':width,'height':height},offline=True)
            page.set_default_timeout(4500)
            page.on('pageerror',lambda err:errors.append(str(err)))
            page.on('request',lambda req:errors.append(req.url) if req.url.startswith('http') else None)
            page.goto(url,wait_until='networkidle')
            assert not errors,errors
            def tab(k):
                page.locator('#tab_'+k).click()
                page.wait_for_selector('#'+k+':visible')
                page.evaluate("window.scrollTo(0,0)")
                assert page.evaluate('document.documentElement.scrollWidth')<=width+1,(width,k)
                if previews and (width>500 or k=='overview'):
                    page.screenshot(path=str(Path(previews)/f'{k}_{width}.png'))
            def n(row):return page.locator(row).count()
            tab('overview')
            assert n('.step')==5 and n('.kpi')==4
            tab('paper')
            assert n('#findings details')==28
            page.select_option('#classFilter','G')
            assert n('#findings details')==1
            page.click('#clearPaper')
            page.fill('#paperSearch','已知载荷的举持')
            assert n('#findings details')==1
            page.click('#findings summary')
            assert n('#findings dd')==20
            page.click('#findings button')
            assert n('#cellResults tbody tr')==144
            page.select_option('#cellTable','VIII')
            assert n('#cellResults tbody tr')==468
            page.select_option('#cellTable','IX')
            page.select_option('#cellState','缺项')
            assert n('#cellResults tbody tr')==5+1
            tab('replay')
            assert n('#groupRows tbody tr')==19
            page.select_option('#platform','96 GB 服务器')
            assert n('#groupRows tbody tr')==2
            page.select_option('#kind','R3-R')
            assert n('#groupRows tbody tr')==0
            page.select_option('#platform','个人电脑')
            assert n('#groupRows tbody tr')==3
            page.locator('#groupRows button').last.click()
            assert n('#sample tbody tr')==10 and n('#sample .cm')==1
            page.select_option('#kind','R1-D')
            assert n('#groupRows tbody tr')==21
            page.select_option('#windowMode','作者窗口 152 条')
            assert n('#windowRows tbody tr')==152
            page.select_option('#groupFilter','weight_all')
            page.select_option('#windowFilter','10')
            assert n('#windowRows tbody tr')==9
            tab('trains')
            assert n('#jobs tbody tr')==16
            page.select_option('#chainFilter','R2-W')
            assert n('#jobs tbody tr')==4
            page.select_option('#curves',index=2)
            assert n('#plot polyline')==2
            tab('compare')
            tab('experiments')
            page.select_option('#jointSel','J4')
            page.select_option('#traceSel',index=1)
            assert n('#traces polyline')==2
            tab('sources')
            assert not page.evaluate("Array.from(document.querySelectorAll('main section')).some(x=>/undefined|NaN|@@[A-Z]/.test(x.textContent))")
            assert not errors, errors
            print('PASS',width,height,'sections',n('main section'),'outbound requests 0')
            page.close()
        browser.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('--chrome')
    p.add_argument('--previews')
    main(**vars(p.parse_args()))
