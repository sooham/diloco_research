"""Render a portable, offline HTML reader, with data and image files embedded."""
from pathlib import Path
import markdown, html, re, base64
root=Path(__file__).resolve().parents[1]
src=(root/'REPORT.md').read_text()
md=markdown.Markdown(extensions=['tables','fenced_code','toc','sane_lists'],extension_configs={'toc':{'toc_depth':'2-2'}})
body=md.convert(src)
def uri(p):
    mime={'.png':'image/png','.csv':'text/csv','.json':'application/json','.py':'text/plain'}.get(p.suffix,'text/plain')
    return 'data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode('ascii')
def embed(m):
    p=root/m[1]
    assert p.is_file()
    return 'src="'+uri(p)+'"'
body=re.sub(r'src="(figures/[^"]+)"',embed,body)
def link(m):
    p=root/m[1]
    assert p.is_file()
    if p.suffix=='.png':return 'href="#'+p.stem+'"'
    return f'download="{p.name}" href="{uri(p)}"'
body=re.sub(r'href="((?:original|analysis|data)/[^"]+)"',link,body)
body=body.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
body=body.replace('<p><img','<p class="chart"><img')
body=body.replace('<p><em>Figure','<p class="caption"><em>Figure')
body=body.replace('<h2 id="abstract">',md.toc+'<h2 id="abstract">')
extra='<section id="gallery"><h2>Original figures</h2><p>These 18 figures are embedded from the archived study. Each can be opened offline.</p>'
for p in sorted((root/'original').glob('*.png')):
    title=p.stem.replace('-',' · ').replace('isoflops','IsoFLOPs').replace('isocommunication','IsoCommunication').replace('isotokens','IsoTokens').replace('isovalidation','IsoValidationLoss')
    extra+=f'<h3 id="{p.stem}">{html.escape(title)}</h3><img src="{uri(p)}" alt="{html.escape(title)}"><p><a href="#top">Return to contents</a></p>'
extra+='</section>'
style="""
*{box-sizing:border-box}html{scroll-padding-top:24px}body{margin:0;background:#f2f5f6;color:#173147;font:17px/1.63 Georgia,"Times New Roman",serif}
main{max-width:1140px;margin:22px auto 64px;background:white;padding:55px 72px 90px;border-top:6px solid #00796c}
h1,h2,h3,table,nav,.toc,blockquote,.caption,pre,.brand{font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
h1,h2,h3{line-height:1.21;letter-spacing:-.027em;color:#102f49;text-wrap:balance}
h1{font-size:clamp(29px,4.2vw,46px);max-width:950px;margin:16px 0 23px}
h2{font-size:30px;padding-top:22px;margin:49px 0 18px;border-top:2px solid #bfdedc}
h3{font-size:22px;margin:31px 0 12px}a{color:#0d6177;text-decoration-color:#9dcbd6;text-underline-offset:3px;overflow-wrap:anywhere}
p,ul,ol{max-width:88ch}li{margin:.48em 0}li::marker{color:#00796c}strong{color:#102d45}
blockquote{background:#ecf6f4;border-left:4px solid #00796c;margin:24px 0;padding:12px 21px;font-size:15px}blockquote p{max-width:none;margin:4px 0}
.brand{font-weight:750;font-size:12px;letter-spacing:1.65px;color:#00796c}
.toc{font-size:14px;margin:24px 0;line-height:1.4}.toc ul{max-width:none;list-style:none;padding:0;columns:2;column-gap:30px}.toc li{break-inside:avoid;margin:0 0 9px}
.scroll{overflow-x:auto;margin:19px 0 26px}table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.35;font-variant-numeric:tabular-nums}
td,th{padding:9px 10px;border-bottom:1px solid #dce6ed;text-align:left}th{vertical-align:bottom;background:#17394f;color:#fff;font-weight:600}
tbody tr:nth-child(even){background:#f1f6f8}td[style*="right"]{white-space:nowrap}img{max-width:100%;height:auto;display:block;margin:25px auto 10px}
p.chart{max-width:none;margin:30px 0 0;border:1px solid #e5ebed}p.chart img{margin:0}.caption{margin:10px 0 24px;font-size:14px;color:#405d6f;max-width:none}
pre{padding:15px 20px;overflow:auto;background:#f0f5f7;font-size:14px}code{font-size:.91em;overflow-wrap:anywhere}
@media(max-width:780px){main{padding:24px 18px;margin:0}.toc ul{columns:1}table{font-size:13px}h2{font-size:25px}body{font-size:16px}}
@media print{body{background:white;font-size:10.6pt}main{margin:0;max-width:none;border:none;padding:0}h1{font-size:25pt}h2{font-size:18pt}h3{font-size:14pt}h1,h2,h3,.chart{break-after:avoid}tr,img,.caption,blockquote{break-inside:avoid}
.scroll{overflow:visible}table{font-size:8pt}td,th{padding:5px}th{background:#dbe7ed;color:#112f42}p{orphans:3;widows:3}#gallery h3{break-before:page}img{max-height:82vh}a{color:#173147;text-decoration:none}}
"""
reader='''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DiLoCo and overlapping subnetworks · English C4 · A–E</title><style>'''+style+'''</style></head><body><main id="top"><div class="brand">DISTRIBUTED LANGUAGE MODEL TRAINING &nbsp; / &nbsp; RESEARCH REPORT</div>'''+body+extra+'</main></body></html>'
(root/'REPORT.html').write_text(reader)
print('Tables',reader.count('<table>'),'images',reader.count('<img '),'bytes',len(reader))
