import io
import zipfile

import pytest

import github_source
import rag_pipeline as rp


def make_zip(files: dict[str, str]) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return data.getvalue()


@pytest.mark.parametrize("url", [
    "https://github.com/owner/my-repo", "github.com/owner/my-repo/", "https://www.github.com/owner/my-repo.git",
])
def test_github_links_are_understood(url):
    assert github_source.parse_github_url(url) == ("owner", "my-repo")


@pytest.mark.parametrize("url", [
    "", "https://example.com/owner/repo", "http://localhost/owner/repo", "https://github.com/owner",
    "https://github.com/owner/repo/tree/main", "https://github.com@evil.com/owner/repo", "https://github.com/owner/..",
])
def test_other_links_are_rejected(url):
    with pytest.raises(ValueError):
        github_source.parse_github_url(url)


def test_extraction_keeps_text_files_inside_the_target(tmp_path):
    target = tmp_path / "target"
    written = github_source.extract_text_files(make_zip({
        "repo-main/src/app.py": "x = 1\n",
        "repo-main/logo.png": "binary",
        "repo-main/../../escaped.py": "bad",
    }), target)
    assert written == 1
    assert [p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()] == ["src/app.py"]
    assert not list(tmp_path.glob("**/escaped.py"))


def test_github_repository_is_indexed_without_leaving_files(monkeypatch):
    data = make_zip({"repo-main/src/pay.py": "def refund_invoice(invoice):\n    return -invoice.total\n"})
    monkeypatch.setattr(github_source, "_download_zip", lambda owner, name, ref: data)
    index = rp.build_github_index("https://github.com/owner/repo")
    assert index.info["repo_path"] == "https://github.com/owner/repo"
    docs = rp.retrieve_only("How is an invoice refunded?", index=index)
    assert docs[0].metadata["relative_path"] == "src/pay.py"
