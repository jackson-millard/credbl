from __future__ import annotations

import io
import zipfile
from unittest.mock import MagicMock, patch

import pytest

from credbl_ai_extract.backend.metadata_ingestion import DocumentTypeKey
from credbl_ai_extract.backend.upload_metadata_inference import (
    InferredUploadMetadataLLM,
    UploadAnalyzeResponse,
    _cap_sample,
    _sample_from_csv,
    _sample_from_docx,
    extract_sample_text,
    infer_upload_metadata_from_sample,
)


def test_cap_sample_truncates() -> None:
    long_text = "x" * 20_000
    assert len(_cap_sample(long_text)) == 12_000


def test_sample_from_csv_first_rows() -> None:
    raw = b"address,city\n1551 Busse Rd,Elk Grove Village\n"
    text = _sample_from_csv(raw)
    assert "1551 Busse Rd" in text
    assert "Elk Grove Village" in text


def test_sample_from_docx_paragraphs() -> None:
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>1551 Busse Road</w:t></w:r></w:p></w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
    text = _sample_from_docx(buf.getvalue())
    assert "1551 Busse Road" in text


def test_extract_sample_text_csv() -> None:
    text = extract_sample_text(b"a,b\n1,2\n", filename="comps.csv")
    assert "1,2" in text


def test_extract_sample_text_doc_returns_empty() -> None:
    assert extract_sample_text(b"fake", filename="report.doc") == ""


def test_extract_sample_text_unsupported_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        extract_sample_text(b"x", filename="file.txt")


def test_infer_upload_metadata_from_sample_maps_response() -> None:
    llm_out = InferredUploadMetadataLLM(
        document_type="offering_memorandum",
        document_type_confidence=0.95,
        property_address="1551 Busse Rd",
        property_address_confidence=0.9,
        city="Elk Grove Village",
        city_confidence=0.85,
        state="IL",
        state_confidence=0.8,
        zip="60007",
        zip_confidence=0.75,
    )
    mock_llm = MagicMock()
    mock_llm.structured_predict.return_value = llm_out

    with patch(
        "credbl_ai_extract.backend.upload_metadata_inference.build_chat_llm",
        return_value=mock_llm,
    ):
        result = infer_upload_metadata_from_sample(
            filename="OM.pdf",
            sample_text="1551 Busse Rd, Elk Grove Village, IL 60007",
        )

    assert isinstance(result, UploadAnalyzeResponse)
    assert result.document_type == DocumentTypeKey.offering_memorandum.value
    assert result.property_address == "1551 Busse Rd"
    assert result.city == "Elk Grove Village"
    assert result.state == "IL"
    assert result.zip == "60007"
    assert result.field_sources["document_type"].value_source == "derived"
    assert result.field_sources["document_type"].confidence == 0.95
    assert result.field_sources["property_address"].confidence == 0.9
    assert result.sample_chars == len("1551 Busse Rd, Elk Grove Village, IL 60007")
    mock_llm.structured_predict.assert_called_once()


def test_infer_normalizes_unknown_document_type() -> None:
    llm_out = InferredUploadMetadataLLM(
        document_type="unknown_type",
        document_type_confidence=0.4,
    )
    mock_llm = MagicMock()
    mock_llm.structured_predict.return_value = llm_out

    with patch(
        "credbl_ai_extract.backend.upload_metadata_inference.build_chat_llm",
        return_value=mock_llm,
    ):
        result = infer_upload_metadata_from_sample(
            filename="x.pdf",
            sample_text="",
        )

    assert result.document_type == DocumentTypeKey.other.value
