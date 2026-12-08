"""Make the exported HTML self-contained: replace the CDN MathJax/require.js tags with an inlined MathJax 3."""
import re, sys
path = sys.argv[2] if len(sys.argv) > 2 else "deep_tree_hessian.html"
html = open(path).read()
mj = open(sys.argv[1]).read()
html = re.sub(r'<script src="https://cdnjs\.cloudflare\.com/ajax/libs/require\.js[^>]*></script>', '', html)
html = re.sub(r'<script src="https://cdnjs\.cloudflare\.com/ajax/libs/mathjax/[^>]*>\s*</script>', '', html)
html = re.sub(r'<!-- MathJax configuration -->\s*<script type="text/x-mathjax-config">.*?</script>', '', html, flags=re.S)
config = """<script>window.MathJax = {tex: {inlineMath: [['$','$'], ['\\\\(','\\\\)']], displayMath: [['$$','$$'], ['\\\\[','\\\\]']], processEscapes: true}, svg: {fontCache: 'global'}};</script>"""
html = html.replace("</head>", config + "<script>" + mj.replace("</script>", "<\\/script>") + "</script></head>", 1)
open(path, "w").write(html)
print("remaining external scripts:", re.findall(r'<script[^>]*src="([^"]*)"', html))
