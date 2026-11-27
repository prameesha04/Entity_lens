import csv
import os
import random

random.seed(42)

TRAIN_SOURCE1_COUNT = 2000
TRAIN_SOURCE2_COUNT = 2500
TRAIN_SOURCE3_COUNT = 2500

TEST_SOURCE1_COUNT = 500
TEST_SOURCE2_COUNT = 700
TEST_SOURCE3_COUNT = 700

COUNTRIES = [
    "India",
    "Singapore",
    "United Kingdom",
    "United States",
    "Australia"
]

CITIES = {
    "India": [
        "Coimbatore",
        "Chennai",
        "Bangalore",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune"
    ],
    "Singapore": [
        "Singapore"
    ],
    "United Kingdom": [
        "London",
        "Manchester",
        "Birmingham"
    ],
    "United States": [
        "New York",
        "Chicago",
        "Austin",
        "Boston"
    ],
    "Australia": [
        "Sydney",
        "Melbourne",
        "Brisbane"
    ]
}

INDUSTRIES = [
    "Technologies",
    "Solutions",
    "Foods",
    "Traders",
    "Logistics",
    "Manufacturing",
    "Healthcare",
    "Education",
    "Finance",
    "Construction",
    "Agriculture",
    "Electronics"
]

PREFIXES = [
    "Blue",
    "Green",
    "Prime",
    "Future",
    "Global",
    "Sunrise",
    "Metro",
    "Bright",
    "Smart",
    "Nova",
    "Ever",
    "Royal",
    "Urban",
    "Golden",
    "Vertex",
    "Alpha",
    "Unity",
    "Vision",
    "Silver"
]

BASE_NAMES = [
    "Tech",
    "Field",
    "Star",
    "Wave",
    "Point",
    "Link",
    "Core",
    "Bridge",
    "Peak",
    "Spark",
    "Edge",
    "Craft",
    "Vista",
    "World",
    "Mart",
    "Works",
    "Hub",
    "Nest",
    "Sphere"
]


def create_directories():
    os.makedirs("dataset/train", exist_ok=True)
    os.makedirs("dataset/test", exist_ok=True)


def random_address(country):
    city = random.choice(CITIES[country])
    building = random.randint(1, 999)
    road_number = random.randint(1, 150)

    road_names = [
        "Main Road",
        "Market Road",
        "MG Road",
        "Industrial Road",
        "Station Road",
        "Park Street",
        "Lake Road",
        "Central Avenue"
    ]

    road = random.choice(road_names)

    postal = random.randint(10000, 99999)

    return f"{building} {road_number} {road}, {city} {postal}"


def create_master_business(master_id):
    country = random.choice(COUNTRIES)
    city = random.choice(CITIES[country])

    prefix = random.choice(PREFIXES)
    base = random.choice(BASE_NAMES)
    industry = random.choice(INDUSTRIES)

    business_name = f"{prefix} {base} {industry}"

    address = random_address(country)

    return {
        "master_id": master_id,
        "business_name": business_name,
        "business_address": address,
        "country": country,
        "city": city
    }


def name_variations(name):
    variations = []

    variations.append(name)
    variations.append(name.replace(" Technologies", " Technology"))
    variations.append(name.replace(" Solutions", " Solution"))
    variations.append(name.replace(" Manufacturing", " Mfg"))
    variations.append(name.replace(" Healthcare", " Health Care"))
    variations.append(name.replace(" Electronics", " Electronic"))
    variations.append(name.replace(" Traders", " Trading"))
    variations.append(name.replace(" Foods", " Food"))
    variations.append(name.replace(" Logistics", " Logistic"))

    variations.append(name.replace(" ", "  "))

    words = name.split()

    if len(words) >= 3:
        variations.append(" ".join(words[::-1]))

    variations.append(name.upper())
    variations.append(name.lower())

    return list(dict.fromkeys(variations))


def address_variations(address):
    variations = []

    variations.append(address)

    variations.append(
        address.replace("Road", "Rd")
        .replace("Street", "St")
        .replace("Avenue", "Ave")
    )

    variations.append(
        address.replace("Road", "Rd.")
        .replace("Street", "St.")
        .replace("Avenue", "Ave.")
    )

    variations.append(address.replace(",", ""))

    variations.append(address.replace(" ", "  "))

    return list(dict.fromkeys(variations))


def create_variant(master, source_number, entity_number):
    name = random.choice(name_variations(master["business_name"]))
    address = random.choice(address_variations(master["business_address"]))

    if random.random() < 0.25:
        name = name.replace(".", "")

    if random.random() < 0.15:
        words = name.split()

        if len(words) > 2:
            index = random.randint(0, len(words) - 1)
            words[index] = words[index][:-1] if len(words[index]) > 3 else words[index]
            name = " ".join(words)

    if random.random() < 0.10:
        address = address.split(",")[0]

    return {
        "entity_id": f"S{source_number}_{entity_number:05d}",
        "business_name": name,
        "business_address": address,
        "country": master["country"],
        "master_id": master["master_id"]
    }


def create_unrelated_business(entity_number, source_number):
    country = random.choice(COUNTRIES)
    master = create_master_business(f"UNRELATED_{source_number}_{entity_number}")

    return {
        "entity_id": f"S{source_number}_{entity_number:05d}",
        "business_name": master["business_name"],
        "business_address": master["business_address"],
        "country": master["country"],
        "master_id": master["master_id"]
    }


def write_tsv(path, records):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t")

        writer.writerow([
            "entity_id",
            "business_name",
            "business_address",
            "country"
        ])

        for record in records:
            writer.writerow([
                record["entity_id"],
                record["business_name"],
                record["business_address"],
                record["country"]
            ])


def write_ground_truth(path, source1_records, source2_records, source3_records):
    source2_map = {}
    source3_map = {}

    for record in source2_records:
        source2_map.setdefault(record["master_id"], []).append(record["entity_id"])

    for record in source3_records:
        source3_map.setdefault(record["master_id"], []).append(record["entity_id"])

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t")

        writer.writerow([
            "source1_entity_id",
            "matched_entity_ids"
        ])

        for record in source1_records:
            master_id = record["master_id"]

            matches = (
                source2_map.get(master_id, [])
                + source3_map.get(master_id, [])
            )

            writer.writerow([
                record["entity_id"],
                ",".join(matches)
            ])


def generate_dataset(
    prefix,
    source1_count,
    source2_count,
    source3_count
):
    masters = []

    total_masters = source1_count

    for i in range(1, total_masters + 1):
        masters.append(
            create_master_business(f"{prefix}_MASTER_{i:05d}")
        )

    source1 = []

    for i, master in enumerate(masters, start=1):
        source1.append(
            {
                "entity_id": f"S1_{i:05d}",
                "business_name": master["business_name"],
                "business_address": master["business_address"],
                "country": master["country"],
                "master_id": master["master_id"]
            }
        )

    source2 = []
    source3 = []

    source2_counter = 1
    source3_counter = 1

    for master in masters:

        if len(source2) >= source2_count:
            break

        if random.random() < 0.85:
            source2.append(
                create_variant(
                    master,
                    2,
                    source2_counter
                )
            )
            source2_counter += 1

    for master in masters:

        if len(source3) >= source3_count:
            break

        if random.random() < 0.75:
            source3.append(
                create_variant(
                    master,
                    3,
                    source3_counter
                )
            )
            source3_counter += 1

    while len(source2) < source2_count:
        source2.append(
            create_unrelated_business(
                source2_counter,
                2
            )
        )
        source2_counter += 1

    while len(source3) < source3_count:
        source3.append(
            create_unrelated_business(
                source3_counter,
                3
            )
        )
        source3_counter += 1

    random.shuffle(source2)
    random.shuffle(source3)

    write_tsv(
        f"dataset/{prefix}/source1.tsv",
        source1
    )

    write_tsv(
        f"dataset/{prefix}/source2.tsv",
        source2
    )

    write_tsv(
        f"dataset/{prefix}/source3.tsv",
        source3
    )

    return source1, source2, source3


def main():
    create_directories()

    print("Generating synthetic training dataset...")

    train_source1, train_source2, train_source3 = generate_dataset(
        "train",
        TRAIN_SOURCE1_COUNT,
        TRAIN_SOURCE2_COUNT,
        TRAIN_SOURCE3_COUNT
    )

    write_tsv(
        "dataset/train/train_source1.tsv",
        train_source1
    )

    write_tsv(
        "dataset/train/train_source2.tsv",
        train_source2
    )

    write_tsv(
        "dataset/train/train_source3.tsv",
        train_source3
    )

    write_ground_truth(
        "dataset/train/train_ground_truth.tsv",
        train_source1,
        train_source2,
        train_source3
    )

    print("Training dataset created.")

    print("Generating synthetic test dataset...")

    test_source1, test_source2, test_source3 = generate_dataset(
        "test",
        TEST_SOURCE1_COUNT,
        TEST_SOURCE2_COUNT,
        TEST_SOURCE3_COUNT
    )

    write_tsv(
        "dataset/test/test_source1.tsv",
        test_source1
    )

    write_tsv(
        "dataset/test/test_source2.tsv",
        test_source2
    )

    write_tsv(
        "dataset/test/test_source3.tsv",
        test_source3
    )

    write_ground_truth(
        "dataset/test/test_ground_truth.tsv",
        test_source1,
        test_source2,
        test_source3
    )

    print("Test dataset created.")
    print()
    print("Synthetic dataset generation completed successfully.")
    print()
    print("Files created:")
    print("dataset/train/train_source1.tsv")
    print("dataset/train/train_source2.tsv")
    print("dataset/train/train_source3.tsv")
    print("dataset/train/train_ground_truth.tsv")
    print("dataset/test/test_source1.tsv")
    print("dataset/test/test_source2.tsv")
    print("dataset/test/test_source3.tsv")
    print("dataset/test/test_ground_truth.tsv")


if __name__ == "__main__":
    main()