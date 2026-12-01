# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rebuild editable PDF/SVG concept diagrams; PNGs are raster previews."""

from html import escape
from pathlib import Path

import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas


class Figure:
    def __init__(self, name, width, height):
        self.path = Path(__file__).parent / name
        self.width, self.height = width, height
        self.pdf = canvas.Canvas(
            str(self.path.with_suffix(".pdf")), pagesize=(width, height)
        )
        self.pdf.setTitle(name.replace("_", " "))
        self.svg = [
            (
                '<svg xmlns="http://www.w3.org/2000/svg" '
                f'width="{width}" height="{height}" '
                f'viewBox="0 0 {width} {height}">'
            ),
            '<rect width="100%" height="100%" fill="white"/>',
        ]

    def text(self, x, y, text, size=12, bold=False, color="#203246", anchor="middle"):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        method = (
            self.pdf.drawCentredString if anchor == "middle" else self.pdf.drawString
        )
        method(x, self.height - y, text)
        self.svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
            'font-family="Arial, sans-serif" '
            f'font-size="{size}" font-weight="{"bold" if bold else "normal"}" '
            f'fill="{color}">{escape(text)}</text>'
        )

    def box(
        self,
        x,
        y,
        width,
        height,
        title,
        lines,
        *,
        planned=False,
        fill="#EFF5FA",
        size=12,
    ):
        border = "#62768B" if planned else "#284B68"
        self.pdf.setStrokeColor(HexColor(border))
        self.pdf.setFillColor(HexColor(fill))
        self.pdf.setLineWidth(1.4)
        self.pdf.setDash([5, 3] if planned else [])
        self.pdf.roundRect(
            x, self.height - y - height, width, height, 7, fill=1, stroke=1
        )
        self.pdf.setDash([])
        dash = ' stroke-dasharray="5 3"' if planned else ""
        self.svg.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="7" '
            f'fill="{fill}" stroke="{border}" stroke-width="1.4"{dash}/>'
        )
        self.text(x + width / 2, y + 24, title, size=size, bold=True)
        for i, line in enumerate(lines):
            self.text(x + width / 2, y + 45 + i * 17, line, size=size - 1)

    def arrow(self, points, *, planned=False, color="#47637C"):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setLineWidth(1.5)
        self.pdf.setDash([5, 3] if planned else [])
        path = self.pdf.beginPath()
        path.moveTo(points[0][0], self.height - points[0][1])
        for x, y in points[1:]:
            path.lineTo(x, self.height - y)
        self.pdf.drawPath(path)
        self.pdf.setDash([])
        x, y = points[-1]
        px, py = points[-2]
        dx, dy = x - px, y - py
        length = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / length, dy / length
        head = [
            (x, y),
            (x - 7 * ux + 3 * uy, y - 7 * uy - 3 * ux),
            (x - 7 * ux - 3 * uy, y - 7 * uy + 3 * ux),
        ]
        triangle = self.pdf.beginPath()
        triangle.moveTo(head[0][0], self.height - head[0][1])
        for hx, hy in head[1:]:
            triangle.lineTo(hx, self.height - hy)
        triangle.close()
        self.pdf.drawPath(triangle, fill=1, stroke=0)
        dash = ' stroke-dasharray="5 3"' if planned else ""
        self.svg.append(
            '<polyline points="'
            + " ".join(f"{x},{y}" for x, y in points)
            + f'" fill="none" stroke="{color}" stroke-width="1.5"{dash}/>'
        )
        self.svg.append(
            '<polygon points="'
            + " ".join(f"{x},{y}" for x, y in head)
            + f'" fill="{color}"/>'
        )

    def save(self):
        self.pdf.showPage()
        self.pdf.save()
        self.svg.append("</svg>")
        self.path.with_suffix(".svg").write_text("\n".join(self.svg) + "\n")
        with pymupdf.open(self.path.with_suffix(".pdf")) as document:
            document[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(
                self.path.with_suffix(".png")
            )


def architecture():
    fig = Figure("system_architecture", 780, 405)
    fig.text(
        390,
        23,
        "PSP-KV: page precision, physical state, and device execution",
        16,
        True,
    )
    fig.box(
        20,
        50,
        150,
        84,
        "vLLM request state",
        ["Token slots + block table", "Page completion events"],
    )
    fig.box(
        195,
        50,
        175,
        84,
        "Seal-time decision",
        ["f(K,V) = max(eK, eV)", "Keep FP16 or encode INT8"],
        fill="#EAF5F1",
    )
    fig.box(
        395,
        50,
        185,
        84,
        "Stored-page descriptor",
        ["Format + byte offset", "Independent K/V scales"],
    )
    fig.box(
        605,
        50,
        155,
        84,
        "Attention reader",
        ["Load compressed tiles", "QK / softmax / PV"],
    )
    for left, right in ((170, 195), (370, 395), (580, 605)):
        fig.arrow([(left, 92), (right, 92)])
    fig.text(
        390,
        158,
        "Current f-based policy: Ascend. CUDA policy alignment remains pending.",
        11,
    )
    fig.arrow([(683, 134), (683, 181), (200, 181), (200, 212)])
    fig.arrow([(683, 181), (580, 181), (580, 212)])
    fig.text(390, 201, "Alternative deployments; not a GPU-NPU distributed request", 11)
    fig.box(
        20,
        212,
        360,
        99,
        "CUDA backend: RTX 5090 D v2",
        [
            "FP8 / integer branches in source",
            "Target-device dispatch and quality: pending",
        ],
        planned=True,
        fill="#F1F4FC",
        size=14,
    )
    fig.box(
        400,
        212,
        360,
        99,
        "Ascend backend: 910B3",
        [
            "FP16 / INT8 mixed-page prototype",
            "UB tiles + Vector attention + split merge",
        ],
        fill="#EAF5F1",
        size=14,
    )
    fig.box(
        20,
        330,
        740,
        51,
        "Serving extensions (planned)",
        [
            (
                "Capability registry + consistent publish + online reclaim"
                " -> scheduler-visible capacity"
            )
        ],
        planned=True,
        fill="#FAF4E8",
        size=12,
    )
    fig.text(
        390,
        398,
        "Solid: prototype mechanism. Dashed: planned component or validation.",
        10,
    )
    fig.save()


def lifecycle():
    fig = Figure("page_lifecycle", 780, 346)
    fig.text(
        390,
        23,
        "One decision per complete page-head; incomplete tails stay FP16",
        16,
        True,
    )
    fig.box(
        20,
        90,
        175,
        85,
        "Mutable FP16 tail",
        ["Append K and V", "Keep original values"],
        fill="#EFF5FA",
        size=14,
    )
    fig.box(
        245,
        90,
        220,
        85,
        "Seal + evaluate",
        ["Final token included in scales", "Compute eK and eV in UB"],
        fill="#EAF5F1",
        size=14,
    )
    fig.arrow([(195, 132), (245, 132)])
    fig.text(220, 84, "page full", 11)
    fig.box(
        535,
        45,
        225,
        74,
        "Sealed INT8",
        ["Both errors finite; f <= tau"],
        fill="#EAF5F1",
        size=14,
    )
    fig.box(
        535,
        151,
        225,
        74,
        "Sealed FP16 fallback",
        ["Retain original GM payload"],
        fill="#EFF5FA",
        size=14,
    )
    fig.arrow([(465, 132), (495, 132), (495, 82), (535, 82)])
    fig.arrow([(495, 132), (495, 188), (535, 188)])
    fig.text(493, 58, "accept", 11)
    fig.text(493, 214, "reject", 11)
    fig.text(245, 213, "K/V scales are independent; selected format is shared.", 11)
    fig.box(
        20,
        246,
        740,
        61,
        "Concurrent-serving protocol (planned)",
        [
            (
                "Consistent metadata publish -> reader completion"
                " -> reclaim / copy-on-write / reuse"
            )
        ],
        planned=True,
        fill="#FAF4E8",
        size=13,
    )
    fig.text(
        390,
        333,
        "Policy / reader implemented; online reclaim / concurrent publish planned.",
        10,
    )
    fig.save()


if __name__ == "__main__":
    architecture()
    lifecycle()
