import sqlite3
import datetime
import os

DB_NAME = "satellite_engine.db"
LOG_FILE = "process.log"

def setup_database():
    """Initializes the SQLite database and creates the required table."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    # Create the flood_events table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS flood_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            location_name TEXT NOT NULL,
            pre_date TEXT NOT NULL,
            post_date TEXT NOT NULL,
            total_area_km2 REAL NOT NULL,
            flooded_area_km2 REAL NOT NULL,
            risk_status TEXT NOT NULL
        )
    ''')
    
    conn.commit()
    conn.close()

def log_process(location_name, success):
    """Appends to the detailed log file (process.log)."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status = "SUCCESS" if success else "FAILED"
    log_entry = f"[{timestamp}] - Location: {location_name} - Detection: {status}\n"
    
    with open(LOG_FILE, 'a') as f:
        f.write(log_entry)

def insert_flood_event(location_name, pre_date, post_date, total_area, flooded_area):
    """Inserts the detected flood event data into the DB."""
    # Determine risk status (High Risk if > 50 sq km flooded area)
    risk_status = 'High Risk' if flooded_area > 50.0 else 'Low Risk'
    
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO flood_events (location_name, pre_date, post_date, total_area_km2, flooded_area_km2, risk_status)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (location_name, pre_date, post_date, total_area, flooded_area, risk_status))
    
    conn.commit()
    conn.close()
    
    # Log successful execution
    log_process(location_name, True)

def print_database_contents():
    """Reads the database and prints all the stored flood events to the terminal."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM flood_events")
    rows = cursor.fetchall()
    
    print("\n" + "="*80)
    print(" SATELLITE ENGINE DB: FLOOD EVENTS TABLE ")
    print("="*80)
    print(f"{'ID':<5} | {'Location':<15} | {'Pre-Date':<10} | {'Post-Date':<10} | {'Total Area':<10} | {'Flooded Area':<12} | {'Risk Status':<12}")
    print("-" * 80)
    for row in rows:
        print(f"{row[0]:<5} | {row[1]:<15} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10.2f} | {row[5]:<12.2f} | {row[6]:<12}")
    print("="*80 + "\n")
    
    conn.close()

if __name__ == "__main__":
    setup_database()
    
    # Using the exact data from our Phase 3 calculation:
    loc = "Mumbai"
    pre = "2024-05"
    post = "2024-08"
    total_km2 = 1241.62
    flood_delta = 118.13
    
    # Insert Phase 3 result
    insert_flood_event(loc, pre, post, total_km2, flood_delta)
    
    # Output to verify
    print_database_contents()
