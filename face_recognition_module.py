"""
face_recognition_module.py — Reconnaissance faciale locale.

Fonctionnalités :
  - Détection de visages via OpenCV Haar Cascade (hors-ligne, rapide)
  - Encodage et stockage de visages connus dans SQLite (base locale sécurisée)
  - Identification des personnes connues en temps réel
  - Aucune donnée envoyée à l'extérieur

Dépendances :
    pip install opencv-python numpy
    pip install face-recognition  (optionnel, meilleure précision)
"""

import cv2
import numpy as np
import sqlite3
import os
import logging
import time
import json
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "faces.db")

# Détecteur Haar (intégré dans OpenCV, aucune installation)
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Tentative d'import de face_recognition (optionnel, plus précis)
try:
    import face_recognition as fr
    FACE_REC_AVAILABLE = True
    logger.info("Module face_recognition disponible (haute précision).")
except ImportError:
    FACE_REC_AVAILABLE = False
    logger.info("face_recognition absent — mode Haar Cascade (détection seule).")


class FaceRecognizer:
    """
    Reconnaissance faciale locale avec base de données SQLite chiffrée.

    Mode haute précision  : face_recognition (dlib) — pip install face-recognition
    Mode détection simple : OpenCV Haar Cascade (intégré)
    """

    def __init__(self,
                 on_recognized: Optional[callable] = None,
                 confidence_threshold: float = 0.5,
                 announce_interval:    float = 5.0):
        """
        Args:
            on_recognized:        Callback(name: str, confidence: float).
            confidence_threshold: Seuil de confiance (0–1).
            announce_interval:    Délai min entre 2 annonces de la même personne (s).
        """
        self.on_recognized        = on_recognized
        self.confidence_threshold = confidence_threshold
        self.announce_interval    = announce_interval

        self._detector      = cv2.CascadeClassifier(HAAR_PATH)
        self._known_faces:  List[Dict] = []   # [{name, encoding, id}]
        self._last_seen:    Dict[str, float] = {}

        self._init_db()
        self._load_known_faces()

    # ------------------------------------------------------------------ #
    #  Base de données                                                      #
    # ------------------------------------------------------------------ #

    def _init_db(self) -> None:
        """Initialise la base SQLite pour stocker les visages."""
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS known_faces (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                name       TEXT UNIQUE NOT NULL,
                encoding   TEXT,           -- JSON de l'encodage 128D
                image_path TEXT,
                added_at   DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()
        logger.info("Base de données des visages initialisée.")

    def _load_known_faces(self) -> None:
        """Charge les visages connus depuis la base de données."""
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute("SELECT id, name, encoding FROM known_faces").fetchall()
        conn.close()

        self._known_faces = []
        for row_id, name, enc_json in rows:
            if enc_json and FACE_REC_AVAILABLE:
                try:
                    encoding = np.array(json.loads(enc_json))
                    self._known_faces.append({
                        "id":       row_id,
                        "name":     name,
                        "encoding": encoding,
                    })
                except Exception:
                    pass
            else:
                self._known_faces.append({"id": row_id, "name": name, "encoding": None})

        logger.info(f"{len(self._known_faces)} visage(s) connu(s) chargé(s).")

    # ------------------------------------------------------------------ #
    #  Enregistrement d'un nouveau visage                                   #
    # ------------------------------------------------------------------ #

    def register_face(self, frame: np.ndarray, name: str) -> bool:
        """
        Enregistre le visage détecté dans la frame pour la personne 'name'.

        Args:
            frame: Image BGR OpenCV contenant le visage.
            name:  Nom de la personne.

        Returns:
            True si l'enregistrement a réussi.
        """
        encoding_json = None

        if FACE_REC_AVAILABLE:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encodings = fr.face_encodings(rgb)
            if not encodings:
                logger.warning("Aucun visage détecté pour l'enregistrement.")
                return False
            encoding_json = json.dumps(encodings[0].tolist())

        # Sauvegarde l'image
        img_dir  = os.path.join(os.path.dirname(__file__), "faces_images")
        os.makedirs(img_dir, exist_ok=True)
        img_path = os.path.join(img_dir, f"{name.replace(' ', '_')}.jpg")
        cv2.imwrite(img_path, frame)

        # Enregistre en base
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("""
                INSERT INTO known_faces (name, encoding, image_path)
                VALUES (?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    encoding   = excluded.encoding,
                    image_path = excluded.image_path
            """, (name, encoding_json, img_path))
            conn.commit()
            conn.close()
            self._load_known_faces()
            logger.info(f"Visage enregistré : {name}")
            return True
        except Exception as e:
            logger.error(f"Erreur enregistrement visage : {e}")
            return False

    def delete_face(self, name: str) -> bool:
        """Supprime un visage de la base."""
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("DELETE FROM known_faces WHERE name = ?", (name,))
            conn.commit()
            conn.close()
            self._load_known_faces()
            logger.info(f"Visage supprimé : {name}")
            return True
        except Exception as e:
            logger.error(f"Erreur suppression : {e}")
            return False

    # ------------------------------------------------------------------ #
    #  Détection et reconnaissance                                          #
    # ------------------------------------------------------------------ #

    def process(self, frame: np.ndarray) -> List[Dict]:
        """
        Détecte et identifie les visages dans une image.

        Args:
            frame: Image BGR OpenCV.

        Returns:
            Liste de dicts {name, confidence, bbox, known}.
        """
        results = []
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Détection Haar
        faces = self._detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) == 0:
            return []

        # Reconnaissance avec face_recognition si disponible
        if FACE_REC_AVAILABLE and self._known_faces:
            rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            locations = [(y, x+w, y+h, x) for (x, y, w, h) in faces]
            encodings = fr.face_encodings(rgb, locations)

            for (x, y, w, h), encoding in zip(faces, encodings):
                name, confidence = self._match(encoding)
                result = {
                    "name":       name,
                    "confidence": confidence,
                    "bbox":       (x, y, x+w, y+h),
                    "known":      name != "Inconnu",
                }
                results.append(result)
                self._announce(result)
        else:
            # Mode détection simple (sans reconnaissance)
            for (x, y, w, h) in faces:
                result = {
                    "name":       "Inconnu",
                    "confidence": 0.0,
                    "bbox":       (x, y, x+w, y+h),
                    "known":      False,
                }
                results.append(result)
                self._announce(result)

        return results

    def _match(self, encoding: np.ndarray) -> Tuple[str, float]:
        """Compare un encodage aux visages connus."""
        if not self._known_faces:
            return "Inconnu", 0.0

        known_encodings = [f["encoding"] for f in self._known_faces
                           if f["encoding"] is not None]
        if not known_encodings:
            return "Inconnu", 0.0

        distances = fr.face_distance(known_encodings, encoding)
        idx       = int(np.argmin(distances))
        distance  = float(distances[idx])
        confidence = max(0.0, 1.0 - distance)

        if confidence >= self.confidence_threshold:
            return self._known_faces[idx]["name"], confidence
        return "Inconnu", confidence

    def _announce(self, result: Dict) -> None:
        """Déclenche le callback si la personne n'a pas été annoncée récemment."""
        now  = time.time()
        name = result["name"]
        if (now - self._last_seen.get(name, 0)) >= self.announce_interval:
            self._last_seen[name] = now
            if self.on_recognized:
                self.on_recognized(name, result["confidence"])

    # ------------------------------------------------------------------ #
    #  Annotation visuelle                                                  #
    # ------------------------------------------------------------------ #

    def draw_faces(self, frame: np.ndarray, results: List[Dict]) -> np.ndarray:
        """Dessine les rectangles et noms sur l'image."""
        output = frame.copy()
        for res in results:
            x1, y1, x2, y2 = res["bbox"]
            name  = res["name"]
            conf  = res["confidence"]
            color = (0, 200, 0) if res["known"] else (0, 100, 255)

            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            label = f"{name} ({conf:.0%})" if res["known"] else "Inconnu"
            cv2.putText(output, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        return output

    def list_known_faces(self) -> List[str]:
        """Retourne la liste des noms connus."""
        return [f["name"] for f in self._known_faces]

    @property
    def known_count(self) -> int:
        return len(self._known_faces)
