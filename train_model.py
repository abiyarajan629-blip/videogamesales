import csv, random, collections

rows = list(csv.DictReader(open("practice_games.csv")))
for row in rows:
    row["global_sales"] = float(row["global_sales"])
    row["year"] = int(row["year"])
random.Random(42).shuffle(rows)
test, train = rows[:60], rows[60:]
mean = sum(r["global_sales"] for r in train) / len(train)

# Safe features only: platform, genre, publisher, year.
# Regional sales are excluded to avoid target leakage.
# This simple model adds the average effect of each safe feature.
