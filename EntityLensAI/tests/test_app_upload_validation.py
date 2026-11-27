import io
import unittest
from pathlib import Path
import pandas as pd

from app import parse_uploaded_file, validate_uploaded_source


class DummyUploadedFile:
    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = content
        self.size = len(content)

    def getvalue(self):
        return self._content


class AppUploadValidationTests(unittest.TestCase):
    def test_valid_csv_parsing_and_validation(self):
        csv_content = b"entity_id,business_name,business_address,country\nC1,Acme Corp,123 Main St,India\nC2,Beta LLC,456 High St,Singapore\n"
        uploaded = DummyUploadedFile("source1.csv", csv_content)
        df, err = parse_uploaded_file(uploaded)
        self.assertIsNone(err)
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 2)
        report = validate_uploaded_source(df, "source1")
        self.assertTrue(report["valid"])
        self.assertEqual(len(report["errors"]), 0)
        self.assertEqual(report["record_count"], 2)

    def test_valid_tsv_parsing_and_validation(self):
        tsv_content = b"entity_id\tbusiness_name\tbusiness_address\tcountry\nT1\tAlpha Corp\t123 Main St\tUnited States\nT2\tGamma Inc\t789 Park Ave\tAustralia\n"
        uploaded = DummyUploadedFile("source2.tsv", tsv_content)
        df, err = parse_uploaded_file(uploaded)
        self.assertIsNone(err)
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 2)
        report = validate_uploaded_source(df, "source2")
        self.assertTrue(report["valid"])
        self.assertEqual(len(report["errors"]), 0)

    def test_missing_required_columns(self):
        csv_content = b"entity_id,business_name\nC1,Acme Corp\n"
        uploaded = DummyUploadedFile("source1.csv", csv_content)
        df, err = parse_uploaded_file(uploaded)
        self.assertIsNone(err)
        report = validate_uploaded_source(df, "source1")
        self.assertFalse(report["valid"])
        self.assertTrue(any("Missing required columns" in e for e in report["errors"]))

    def test_duplicate_entity_ids(self):
        csv_content = b"entity_id,business_name,business_address,country\nC1,Acme Corp,123 Main St,India\nC1,Acme Dupe,456 High St,India\n"
        uploaded = DummyUploadedFile("source1.csv", csv_content)
        df, err = parse_uploaded_file(uploaded)
        self.assertIsNone(err)
        report = validate_uploaded_source(df, "source1")
        self.assertFalse(report["valid"])
        self.assertTrue(any("duplicate values" in e for e in report["errors"]))

    def test_empty_file(self):
        uploaded = DummyUploadedFile("empty.csv", b"")
        df, err = parse_uploaded_file(uploaded)
        self.assertIsNone(df)
        self.assertIn("empty", err.lower())

    def test_blank_entity_ids(self):
        csv_content = b"entity_id,business_name,business_address,country\n,Acme Corp,123 Main St,India\nC2,Beta LLC,456 High St,Singapore\n"
        uploaded = DummyUploadedFile("source1.csv", csv_content)
        df, err = parse_uploaded_file(uploaded)
        self.assertIsNone(err)
        report = validate_uploaded_source(df, "source1")
        self.assertFalse(report["valid"])
        self.assertTrue(any("null or blank values" in e for e in report["errors"]))

    def test_missing_address_warning_not_fatal(self):
        csv_content = b"entity_id,business_name,business_address,country\nC1,Acme Corp,,India\nC2,Beta LLC,456 High St,Singapore\n"
        uploaded = DummyUploadedFile("source1.csv", csv_content)
        df, err = parse_uploaded_file(uploaded)
        self.assertIsNone(err)
        report = validate_uploaded_source(df, "source1")
        self.assertTrue(report["valid"])
        self.assertEqual(len(report["errors"]), 0)
        self.assertTrue(len(report["warnings"]) > 0)
        self.assertIn("missing addresses", report["warnings"][0].lower())

    def test_preserves_leading_zeros_in_entity_id(self):
        csv_content = b"entity_id,business_name,business_address,country\n000123,Acme Corp,123 Main St,India\n"
        uploaded = DummyUploadedFile("source1.csv", csv_content)
        df, err = parse_uploaded_file(uploaded)
        self.assertIsNone(err)
        self.assertEqual(df["entity_id"].iloc[0], "000123")


if __name__ == "__main__":
    unittest.main()
