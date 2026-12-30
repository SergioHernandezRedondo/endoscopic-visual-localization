import sqlite3

conn = sqlite3.connect("colmap/database.db")

for table in ["keypoints", "matches", "two_view_geometries"]:
    total = conn.execute(f"SELECT SUM(rows) FROM {table}").fetchone()[0]
    print(f"{table}: {total or 0}")

images = dict(conn.execute("SELECT image_id, name FROM images"))

pairs = conn.execute("""
    SELECT pair_id, rows FROM two_view_geometries
    ORDER BY rows DESC
""")

print("\nOld-New inliers:")

for pair_id, rows in pairs:
    id1, id2 = divmod(pair_id, 2147483647)
    name1, name2 = images[id1], images[id2]

    if name1.startswith("old/") != name2.startswith("old/"):
        print(f"{name1} <-> {name2}: {rows}")

conn.close()
