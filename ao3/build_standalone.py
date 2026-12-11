"""Inline data.json into index.html -> standalone.html (opens by double-click, no server)."""
import json
html = open("index.html", encoding="utf-8").read()
data = open("data.json", encoding="utf-8").read().replace("</", "<\\/")
tag = '<script id="data" type="application/json">' + data + "</script>\n"
open("standalone.html", "w", encoding="utf-8").write(html.replace("<script>\n{", tag + "<script>\n{", 1))
print("ok")
