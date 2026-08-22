import sqlite3
import joblib
import numpy as np
from datetime import datetime

class StudentDatabaseManager:
    def __init__(self, db_name="student_predictions.db"):
        self.conn = sqlite3.connect(db_name)
        self.cursor = self.conn.cursor()
        self._create_table()

    def _create_table(self):
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                study_hours REAL,
                attendance_pct REAL,
                previous_marks REAL,
                assignments INTEGER,
                sleep_hours REAL,
                predicted_score REAL
            )
        ''')
        self.conn.commit()

    def log_prediction(self, features, score):
        self.cursor.execute('''
            INSERT INTO predictions 
            (timestamp, study_hours, attendance_pct, previous_marks, assignments, sleep_hours, predicted_score)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *features, score))
        self.conn.commit()
        print(f"[DB LOG] Prediction saved to database.")

# To test this module:
if __name__ == "__main__":
    # Load the optimized model from Upgrade 1
    model = joblib.load('student_model.pkl')
    db = StudentDatabaseManager()
    
    # Mock user input
    test_features = [8.5, 95.0, 88.0, 9, 7.5] 
    
    # Predict and Log
    prediction = model.predict(np.array([test_features]))[0]
    db.log_prediction(test_features, round(prediction, 2))