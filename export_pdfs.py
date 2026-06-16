from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


def markdown_to_pdf(md_path: Path, pdf_path: Path) -> None:
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles = getSampleStyleSheet()
    base = ParagraphStyle(
        "ChineseBody",
        parent=styles["BodyText"],
        fontName="STSong-Light",
        fontSize=10.5,
        leading=16,
        spaceAfter=6,
    )
    h1 = ParagraphStyle("ChineseH1", parent=base, fontSize=18, leading=24, spaceBefore=8, spaceAfter=10)
    h2 = ParagraphStyle("ChineseH2", parent=base, fontSize=14, leading=20, spaceBefore=8, spaceAfter=8)
    code = ParagraphStyle(
        "ChineseCode",
        parent=base,
        fontName="STSong-Light",
        fontSize=8.5,
        leading=12,
        leftIndent=12,
        backColor="#F5F5F5",
    )

    story = []
    in_code = False
    code_lines: list[str] = []
    for raw_line in md_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if line.startswith("```"):
            if in_code:
                story.append(Paragraph("<br/>".join(_escape(item) for item in code_lines) or " ", code))
                story.append(Spacer(1, 0.15 * cm))
                code_lines = []
            in_code = not in_code
            continue
        if in_code:
            code_lines.append(line)
            continue
        if not line:
            story.append(Spacer(1, 0.12 * cm))
        elif line.startswith("# "):
            if story:
                story.append(PageBreak())
            story.append(Paragraph(_escape(line[2:]), h1))
        elif line.startswith("## "):
            story.append(Paragraph(_escape(line[3:]), h2))
        elif line.startswith("- "):
            story.append(Paragraph("• " + _escape(line[2:]), base))
        elif line.startswith("|"):
            story.append(Paragraph(_escape(line), code))
        else:
            story.append(Paragraph(_escape(line), base))

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
    )
    doc.build(story)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> None:
    root = Path(__file__).resolve().parent
    docs = root / "docs"
    markdown_to_pdf(docs / "技术文档.md", docs / "技术文档.pdf")
    markdown_to_pdf(docs / "验证报告.md", docs / "验证报告.pdf")
    print("PDF 导出完成")


if __name__ == "__main__":
    main()
