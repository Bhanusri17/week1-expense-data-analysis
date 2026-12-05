import unittest
import pandas as pd
from clean import clean_expenses

class TestExpenseCleaning(unittest.TestCase):
    def test_normal_cleaning(self):
        data = pd.DataFrame([
            ["A1", "2026-01-01", "Food", "Lunch", 100],
            ["A2", "2026-01-02", "Travel", "Bus", 50],
        ], columns=["id", "date", "category", "description", "amount"])
        result = clean_expenses(data)
        self.assertEqual(len(result), 2)
        self.assertEqual(result["amount"].sum(), 150)

    def test_duplicate_ids_keep_first(self):
        data = pd.DataFrame([
            ["A1", "2026-01-01", "Food", "First", 100],
            ["A1", "2026-01-02", "Food", "Duplicate", 999],
        ], columns=["id", "date", "category", "description", "amount"])
        result = clean_expenses(data)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["description"], "First")

    def test_missing_amount_filled_with_median(self):
        data = pd.DataFrame([
            ["A1", "2026-01-01", "Food", "One", 100],
            ["A2", "2026-01-02", "Food", "Two", None],
            ["A3", "2026-01-03", "Food", "Three", 300],
        ], columns=["id", "date", "category", "description", "amount"])
        result = clean_expenses(data)
        self.assertEqual(result.loc[result["id"] == "A2", "amount"].iloc[0], 200)

    def test_missing_category_gets_unknown(self):
        data = pd.DataFrame([
            ["A1", "2026-01-01", None, "Item", 75],
        ], columns=["id", "date", "category", "description", "amount"])
        result = clean_expenses(data)
        self.assertEqual(result.iloc[0]["category"], "Unknown")

    def test_missing_date_record_is_removed(self):
        data = pd.DataFrame([
            ["A1", None, "Food", "No date", 100],
            ["A2", "2026-01-02", "Food", "Valid", 200],
        ], columns=["id", "date", "category", "description", "amount"])
        result = clean_expenses(data)
        self.assertEqual(result["id"].tolist(), ["A2"])

    def test_negative_amount_is_removed(self):
        data = pd.DataFrame([
            ["A1", "2026-01-01", "Food", "Negative", -10],
            ["A2", "2026-01-02", "Food", "Zero", 0],
        ], columns=["id", "date", "category", "description", "amount"])
        result = clean_expenses(data)
        self.assertEqual(result["id"].tolist(), ["A2"])

    def test_empty_dataset(self):
        data = pd.DataFrame(columns=["id", "date", "category", "description", "amount"])
        result = clean_expenses(data)
        self.assertTrue(result.empty)

    def test_missing_required_column_raises_error(self):
        data = pd.DataFrame([["A1", "2026-01-01"]], columns=["id", "date"])
        with self.assertRaises(ValueError):
            clean_expenses(data)

if __name__ == "__main__":
    unittest.main(verbosity=2)
