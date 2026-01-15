import sqlite3

conn = sqlite3.connect('main_dataset.db')
cursor = conn.cursor()

# Get unique labels from the word dataset
cursor.execute("SELECT DISTINCT label FROM wordDataset")
words = cursor.fetchall()

print("--- PSL WORD VOCABULARY ---")
for word in words:
    print(f"- {word[0]}")

conn.close()