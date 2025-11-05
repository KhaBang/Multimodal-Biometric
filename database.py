import sqlite3
def init_db():
    conn = sqlite3.connect('biometric.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    face_vec BLOB,
                    iris_vec BLOB,
                    fingerprint_vec BLOB,
                    voice_vec BLOB
                )''')
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print("✅ Database created at biometric.db")
