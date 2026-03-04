"""
database.py — Gestion des préférences utilisateur via SQLite.

Ce module gère la persistance des paramètres de l'application :
langue TTS, vitesse de lecture, activation du guidage, etc.
"""

import sqlite3
import os
import logging

# Chemin de la base de données locale
DB_PATH = os.path.join(os.path.dirname(__file__), "vision_assistant.db")

logger = logging.getLogger(__name__)


def get_connection() -> sqlite3.Connection:
    """
    Retourne une connexion à la base de données SQLite.
    La base est créée automatiquement si elle n'existe pas.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Accès aux colonnes par nom
    return conn


def init_db() -> None:
    """
    Initialise la base de données et crée les tables si elles n'existent pas.
    Insère également les valeurs par défaut au premier lancement.
    """
    logger.info("Initialisation de la base de données...")
    conn = get_connection()
    cursor = conn.cursor()

    # Table des préférences utilisateur
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS preferences (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            key         TEXT UNIQUE NOT NULL,
            value       TEXT NOT NULL,
            description TEXT,
            updated_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Table de l'historique OCR
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS ocr_history (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            original     TEXT NOT NULL,
            translated   TEXT,
            lang_source  TEXT,
            lang_target  TEXT,
            created_at   DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Table de l'historique de détection d'objets
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detection_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            objects     TEXT NOT NULL,  -- JSON liste des objets
            confidence  REAL,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Valeurs par défaut (n'insère que si la clé n'existe pas)
    defaults = [
        ("tts_lang",            "fr",        "Langue de la synthèse vocale"),
        ("tts_rate",            "150",       "Vitesse de lecture (mots/min)"),
        ("tts_volume",          "1.0",       "Volume TTS (0.0 à 1.0)"),
        ("ocr_lang",            "fra+eng",   "Langue(s) OCR Tesseract"),
        ("translation_target",  "fr",        "Langue cible pour la traduction"),
        ("translation_source",  "auto",      "Langue source (auto = détection)"),
        ("guidance_enabled",    "1",         "Mode guidage activé (1/0)"),
        ("ocr_enabled",         "1",         "OCR activé (1/0)"),
        ("translation_enabled", "1",         "Traduction activée (1/0)"),
        ("confidence_threshold","0.5",       "Seuil de confiance YOLO"),
        ("announce_interval",   "3.0",       "Délai entre annonces vocales (s)"),
    ]

    for key, value, desc in defaults:
        cursor.execute("""
            INSERT OR IGNORE INTO preferences (key, value, description)
            VALUES (?, ?, ?)
        """, (key, value, desc))

    conn.commit()
    conn.close()
    logger.info("Base de données initialisée avec succès.")


def get_preference(key: str, default=None) -> str:
    """
    Récupère une préférence utilisateur par sa clé.

    Args:
        key:     Nom de la préférence.
        default: Valeur retournée si la clé n'existe pas.

    Returns:
        La valeur sous forme de chaîne, ou `default`.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM preferences WHERE key = ?", (key,))
        row = cursor.fetchone()
        conn.close()
        return row["value"] if row else default
    except sqlite3.Error as e:
        logger.error(f"Erreur lecture préférence '{key}': {e}")
        return default


def set_preference(key: str, value: str) -> bool:
    """
    Met à jour (ou insère) une préférence utilisateur.

    Args:
        key:   Nom de la préférence.
        value: Nouvelle valeur.

    Returns:
        True si succès, False sinon.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO preferences (key, value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value      = excluded.value,
                updated_at = CURRENT_TIMESTAMP
        """, (key, str(value)))
        conn.commit()
        conn.close()
        logger.info(f"Préférence mise à jour : {key} = {value}")
        return True
    except sqlite3.Error as e:
        logger.error(f"Erreur écriture préférence '{key}': {e}")
        return False


def get_all_preferences() -> dict:
    """
    Retourne toutes les préférences sous forme de dictionnaire.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT key, value FROM preferences")
        rows = cursor.fetchall()
        conn.close()
        return {row["key"]: row["value"] for row in rows}
    except sqlite3.Error as e:
        logger.error(f"Erreur lecture préférences: {e}")
        return {}


def save_ocr_entry(original: str, translated: str = None,
                   lang_source: str = "auto", lang_target: str = "fr") -> None:
    """
    Enregistre un résultat OCR dans l'historique.

    Args:
        original:    Texte extrait par OCR.
        translated:  Traduction du texte (optionnel).
        lang_source: Langue source détectée.
        lang_target: Langue cible de traduction.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO ocr_history (original, translated, lang_source, lang_target)
            VALUES (?, ?, ?, ?)
        """, (original, translated, lang_source, lang_target))
        conn.commit()
        conn.close()
    except sqlite3.Error as e:
        logger.error(f"Erreur sauvegarde OCR: {e}")


def save_detection_entry(objects_json: str, confidence: float = 0.0) -> None:
    """
    Enregistre une détection d'objet dans l'historique.

    Args:
        objects_json: JSON des objets détectés.
        confidence:   Confiance moyenne.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO detection_history (objects, confidence)
            VALUES (?, ?)
        """, (objects_json, confidence))
        conn.commit()
        conn.close()
    except sqlite3.Error as e:
        logger.error(f"Erreur sauvegarde détection: {e}")


def get_ocr_history(limit: int = 20) -> list:
    """
    Retourne les dernières entrées OCR.

    Args:
        limit: Nombre maximum de résultats.

    Returns:
        Liste de dictionnaires {original, translated, created_at}.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT original, translated, lang_source, lang_target, created_at
            FROM ocr_history
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]
    except sqlite3.Error as e:
        logger.error(f"Erreur lecture historique OCR: {e}")
        return []


def reset_preferences() -> None:
    """
    Réinitialise toutes les préférences aux valeurs par défaut.
    Supprime et recrée les tables.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("DROP TABLE IF EXISTS preferences")
        conn.commit()
        conn.close()
        init_db()
        logger.info("Préférences réinitialisées.")
    except sqlite3.Error as e:
        logger.error(f"Erreur réinitialisation: {e}")
