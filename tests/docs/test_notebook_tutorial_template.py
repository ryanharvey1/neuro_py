from pathlib import Path
from xml.etree import ElementTree

import pytest


def test_notebook_template_collapses_only_tagged_inputs() -> None:
    nbconvert = pytest.importorskip("nbconvert")
    nbformat = pytest.importorskip("nbformat")
    markdown_renderer = pytest.importorskip("markdown")
    pytest.importorskip("pymdownx")
    template = Path(__file__).resolve().parents[2] / "tools" / "notebook_tutorial.md.j2"
    notebook = nbformat.v4.new_notebook(
        metadata={"language_info": {"name": "python"}},
        cells=[
            nbformat.v4.new_code_cell(
                "signal = load_recording()",
                metadata={"tags": ["collapse-preparation-code"]},
            ),
            nbformat.v4.new_code_cell("spectrum = px.mtspectrumc(signal, fs)"),
            nbformat.v4.new_code_cell(
                "for ax in axes:\n    ax.plot(spectrum)",
                metadata={"tags": ["collapse-plotting-code"]},
                outputs=[
                    nbformat.v4.new_output("display_data", data={"image/png": "YQ=="})
                ],
            ),
            nbformat.v4.new_markdown_cell("Figure caption."),
        ],
    )

    exporter = nbconvert.MarkdownExporter(template_file=str(template))
    markdown, resources = exporter.from_notebook_node(notebook)

    html = markdown_renderer.markdown(
        markdown, extensions=["pymdownx.details", "pymdownx.superfences"]
    )
    page = ElementTree.fromstring(f"<page>{html}</page>")
    prep, plot = page.findall("details")
    assert prep.findtext("summary") == "Show data preparation code"
    assert plot.findtext("summary") == "Show plotting code"
    assert "open" not in prep.attrib and "open" not in plot.attrib
    assert "signal = load_recording()" in "".join(prep.itertext())
    assert "for ax in axes:\n    ax.plot(spectrum)" in "".join(plot.itertext())
    visible_code = page.find("div/pre/code")
    assert visible_code is not None
    assert "spectrum = px.mtspectrumc(signal, fs)" in "".join(visible_code.itertext())
    (image,) = resources["outputs"]
    assert page.find(f"p/img[@src='{image}']") is not None
    assert "Figure caption." in [p.text for p in page.findall("p")]
