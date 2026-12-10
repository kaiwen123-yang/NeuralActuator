"""Build a fully offline reading copy from the committed Markdown, with embedded evidence files."""
from pathlib import Path
import os, re, base64, html, mimetypes, hashlib, shutil, markdown
from html.parser import HTMLParser
A=Path(os.environ['A']).resolve();out=Path(os.environ['OUT'])
def encode(p):
    mime={'.png':'image/png','.tsv':'text/tab-separated-values','.json':'application/json','.txt':'text/plain'}[p.suffix]
    return 'data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode()
def main():
    out.mkdir(parents=True,exist_ok=True)
    source=(A/'README.md').read_text()
    body=markdown.markdown(source,extensions=['tables','fenced_code'])
    headers=[]
    def section(m):
        headers.append(m[1]);return f'<h2 id="s{len(headers)}">'+m[1]+'</h2>'
    body=re.sub(r'<h2>(.*?)</h2>',section,body)
    body=re.sub(r'<h1>.*?</h1>\s*<p>.*?</p>','',body,count=1)
    def pic(m):
        tag=m[0];rel=re.search('src="(.*?)"',tag)[1]
        p=A/rel;assert p.is_file()
        return '<figure>'+tag.replace('src="'+rel+'"','src="'+encode(p)+'"')+'</figure>'
    body=re.sub(r'<p>(<img [^>]+>)</p>',lambda m:pic(m).replace('<p>','').replace('</p>',''),body)
    def alink(m):
        u=m[1]
        if u.startswith('https://'):return m[0]
        p=(A/u).resolve();assert p.is_file(),p
        if p.suffix=='.md':
            rel=p.relative_to(Path(os.environ['KIT'])).as_posix()
            return 'href="https://github.com/kaiwen123-yang/NeuralActuator/blob/main/'+rel+'"'
        return f'download="{p.name}" href="{encode(p)}"'
    body=re.sub('href="([^"]+)"',alink,body)
    body=body.replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
    names=['R2 失败现场','九帧分类','21 条成对结果','门控与时间偏差','重点轨迹','输入替换诊断','结论与限制']
    assert len(headers)==len(names)
    links=''.join(f'<a href="#s{i}"><b>{i:02}</b>{name}</a>' for i,name in enumerate(names,1))
    extra=[]
    for p in sorted(A.rglob('*')):
        if p.is_file() and p.suffix in ('.tsv','.json','.txt') and ('download="'+p.name+'"') not in body:
            extra.append(f'<a download="{p.name}" href="{encode(p)}">{p.name}</a>')
    style="""
    *{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:28px}body{margin:0;background:#f1f5f6;font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:#23384b;line-height:1.82;font-size:16px}
    .shell{max-width:1380px;display:grid;grid-template-columns:214px minmax(0,1fr);margin:auto;align-items:start;padding:24px 26px 55px;gap:28px}
    aside{position:sticky;top:22px;padding-top:14px}aside strong{font-size:18px;letter-spacing:.03em}aside p{font-size:12px;color:#51707e;line-height:1.7}
    aside a{display:block;padding:9px 0;font-size:14px;color:#2e515c;text-decoration:none}aside a:hover{color:#007269}aside b{font:12px ui-monospace,monospace;margin-right:14px;color:#68818c}
    main{min-width:0;background:white;border:1px solid #dfe7eb;border-radius:10px;overflow:hidden}
    .head{padding:34px 46px 30px;background:#102d40;color:white;border-top:6px solid #188678}
    .head p{color:#b7d9df;letter-spacing:.09em;font-size:13px;margin:0 0 12px}
    h1{margin:0;font-size:31px;letter-spacing:.01em;line-height:1.5}h2{margin-top:46px;font-size:24px;color:#113546;border-top:2px solid #178271;padding-top:14px}
    h3{font-size:19px;color:#145c61;margin:30px 0 12px}article{padding:18px 46px 34px}a{color:#006d72;text-underline-offset:3px;overflow-wrap:anywhere}strong{color:#103b48}li{margin:12px 0}
    .metrics{margin:23px 0 0;display:flex;flex-wrap:wrap;gap:8px 35px}.metrics span{display:grid;gap:1px;font-size:12px;color:#bfdbe1}.metrics b{font-size:24px;line-height:1.35;color:white;font-variant-numeric:tabular-nums}
    .table{margin:19px 0;overflow-x:auto;border:1px solid #dae5e8;border-radius:6px}table{width:100%;font-size:13.4px;border-collapse:collapse;font-variant-numeric:tabular-nums;line-height:1.6}
    th,td{text-align:left;padding:9px 11px;border-bottom:1px solid #e2eaec}thead{background:#e2f1ef;color:#174b4b}th,td:first-child{white-space:nowrap}td:first-child{font-weight:600}tr:nth-child(even){background:#f7f9fa}tbody tr:hover{background:#fcf4e9}
    figure{margin:24px 0;border:1px solid #dce6eb;border-radius:5px}img{width:100%;display:block;height:auto}p,li{overflow-wrap:anywhere}details{margin:24px 0;background:#f6f9fa;padding:15px}details a{display:block;font-family:monospace;font-size:14px}summary{cursor:pointer}
    @media(max-width:940px){.shell{display:block;padding:10px}aside{position:static;padding:10px 6px}aside p,aside strong{display:none}aside a{display:inline-block;margin-right:18px;font-size:13px}aside b{margin-right:5px}article,.head{padding:20px}h1{font-size:26px}body{font-size:15px}h2{font-size:21px}td,th{padding:7px 9px;font-size:13px}}
    @media print{aside,details{display:none}.shell,article{display:block;padding:0}main{border:0}.head{print-color-adjust:exact}figure,tr{break-inside:avoid}h2,h3{break-after:avoid}.table{overflow:visible}td,th{font-size:8pt;padding:4px;white-space:normal!important}body{font-size:10pt;background:#fff}}
    """
    doc='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NeuralActuator 独立离线补测</title><style>'+style+'</style></head><body>'
    doc+='<div class="shell"><aside><strong>NeuralActuator</strong><p>第一阶段　/　独立补测<br>2026 年 12 月 10 日</p>'+links+'<p>图表与数据已内嵌。点击表格或 JSON 链接可导出。外部源码和 GitHub 页面需要网络。</p></aside><main>'
    doc+='<header class="head"><p>OMX　/　WSL2　/　RTX 5080 LAPTOP GPU</p><h1>实测状态前向与 MJX 滚动对照</h1><div class="metrics"><span><b>21 条</b>成对轨迹</span><span><b>15,037 步</b>独立前向</span><span><b>170 条</b>文件前缀分类</span><span><b>0 次</b>新增训练</span></div></header>'
    doc+='<article>'+body+'<details><summary>下载其他核验文件</summary>'+''.join(extra)+'</details></article></main></div></body></html>'
    dest=out/'NeuralActuator_独立离线补测报告.html'
    dest.write_text(doc,encoding='utf-8')
    assert doc.count('src="data:image/png;base64,')==9
    for fn,payload in re.findall(r'download="([^"]+)" href="data:[^,]+,([^"]+)"',doc):
        assert base64.b64decode(payload)==next(A.rglob(fn)).read_bytes()
    assert not re.search(r'(LAPTOP-[A-Z0-9]{5}|/home/|/mnt/|file://)',doc)
    for p in [T/'tasks.tsv',T/'events.tsv',T/'groups.tsv',A/'raw/paired.json',A/'evidence/r2_incident.json',A/'figures/temperature.png']:
        shutil.copyfile(p,out/p.name)
    print('Embedded images',doc.count('<img '),'downloads',doc.count('download='),'tables',doc.count('<table>'),dest.stat().st_size)
T=A/'tables'
if __name__=='__main__':main()
