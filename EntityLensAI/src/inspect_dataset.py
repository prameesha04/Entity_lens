import pandas as pd
import os


def inspect_file(path):
    print("\n" + "=" * 60)
    print(path)
    print("=" * 60)

    if not os.path.exists(path):
        print("FILE NOT FOUND")
        return None

    df = pd.read_csv(path, sep="\t")

    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print("Duplicate IDs:", df["entity_id"].duplicated().sum())
    print("Missing values:")
    print(df.isnull().sum())

    print("\nFirst 5 records:")
    print(df.head().to_string(index=False))

    return df


def inspect_ground_truth(path):
    print("\n" + "=" * 60)
    print(path)
    print("=" * 60)

    df = pd.read_csv(path, sep="\t")

    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    no_match = df["matched_entity_ids"].fillna("").eq("").sum()
    with_match = len(df) - no_match

    print("Source 1 records with matches:", with_match)
    print("Source 1 records with NO match:", no_match)

    print("\nFirst 10 ground-truth records:")
    print(df.head(10).to_string(index=False))

    return df


def main():

    print("\nENTITYLENS AI - DATASET INSPECTION")

    train_source1 = inspect_file(
        "dataset/train/train_source1.tsv"
    )

    train_source2 = inspect_file(
        "dataset/train/train_source2.tsv"
    )

    train_source3 = inspect_file(
        "dataset/train/train_source3.tsv"
    )

    train_ground_truth = inspect_ground_truth(
        "dataset/train/train_ground_truth.tsv"
    )

    test_source1 = inspect_file(
        "dataset/test/test_source1.tsv"
    )

    test_source2 = inspect_file(
        "dataset/test/test_source2.tsv"
    )

    test_source3 = inspect_file(
        "dataset/test/test_source3.tsv"
    )

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print("Training Source 1:", len(train_source1))
    print("Training Source 2:", len(train_source2))
    print("Training Source 3:", len(train_source3))

    print("Test Source 1:", len(test_source1))
    print("Test Source 2:", len(test_source2))
    print("Test Source 3:", len(test_source3))

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    main()