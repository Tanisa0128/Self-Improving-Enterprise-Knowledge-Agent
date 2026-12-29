import sqlite3
import numpy as np
import json
from config import SIMILARITY_THRESHOLD
from models import embed
from config import BASE_DIR
DB_PATH = BASE_DIR/"knowledge_gaps.db"

def initialize_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_gaps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT NOT NULL,
            evidence_status TEXT NOT NULL,
            reason TEXT NOT NULL,
            embedding TEXT NOT NULL,
            occurrence_count INTEGER DEFAULT 1,
            review_status TEXT DEFAULT 'pending',
            first_reported_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            last_reported_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(query, evidence_status)
        )
    """)

    conn.commit()
    conn.close()

def cosine_similarity(vector1, vector2):
    return np.dot(vector1, vector2) / (
        np.linalg.norm(vector1) * np.linalg.norm(vector2))

def find_duplicate(cursor, embedding, evidence_status):

    cursor.execute("""
        SELECT id, embedding
        FROM knowledge_gaps
        WHERE evidence_status = ?
    """, (evidence_status,))

    records = cursor.fetchall()

    best_match = None
    best_score = -1.0

    for gap_id, stored_embedding in records:
        stored_vector = json.loads(stored_embedding)
        score = cosine_similarity(embedding, stored_vector)
        if score >= SIMILARITY_THRESHOLD and score > best_score:
            best_score = score
            best_match = gap_id

    return best_match

def generate_gap_embedding(gap):
    text = (
        f"Question: {gap['query']}\n"
        f"Reason: {gap['reason']}"
    )
    return embed.embed_query(text)

def save_knowledge_gap(gap):

    # Extract knowledge-gap details
    query = " ".join(gap["query"].split())
    status = gap["status"]
    reason = gap["reason"]

    # Generate the embedding
    embedding = generate_gap_embedding(gap)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    try:
        cursor.execute("BEGIN IMMEDIATE")

        # Check whether the exact question already exists
        cursor.execute("""
            SELECT id FROM knowledge_gaps
            WHERE query = ? AND evidence_status = ?
            """, (query, status))

        exact_match = cursor.fetchone()

        # Find the existing knowledge-gap ID
        if exact_match:
            gap_id = exact_match[0]
        else:
            gap_id = find_duplicate(cursor, embedding, status)

        # If a duplicate exists, update the existing record
        if gap_id is not None:
            cursor.execute("""
                UPDATE knowledge_gaps
                SET occurrence_count = occurrence_count + 1,
                    last_reported_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (gap_id,))
            action = "updated"

        # Otherwise, create a new record
        else:
            cursor.execute("""
                INSERT INTO knowledge_gaps
                    (query, evidence_status, reason, embedding)
                VALUES (?, ?, ?, ?)
            """, (
                query,
                status,
                reason,
                json.dumps(embedding)
            ))
            gap_id = cursor.lastrowid
            action = "created"
        # Save the changes permanently
        conn.commit()
        return gap_id, action
    finally:
        conn.close()


def get_pending_knowledge_gaps():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    try:
        cursor.execute("""
            SELECT id, query, evidence_status, reason,
                   occurrence_count, review_status,
                   first_reported_at, last_reported_at
            FROM knowledge_gaps
            WHERE review_status = 'pending'
            ORDER BY occurrence_count DESC
        """)

        records = cursor.fetchall()
        results = []
        for record in records:
         results.append(dict(record))
        return results
    
    finally:
        conn.close()

def get_knowledge_gap(gap_id):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    try:
        cursor.execute("""
            SELECT id, query, evidence_status, reason,
                   review_status, occurrence_count
            FROM knowledge_gaps
            WHERE id = ?
        """, (gap_id,))
        record = cursor.fetchone()
        if record is not None:
            return dict(record)
        return None
    finally:
        conn.close()