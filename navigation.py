"""
navigation.py — Navigation intelligente avec simulation GPS sur PC.

Fonctionnalités :
  - Simulation GPS avec waypoints prédéfinis
  - Calcul de direction entre position actuelle et destination
  - Indications vocales de navigation (gauche, droite, tout droit)
  - Historique de trajet
  - Alertes de proximité (destination atteinte)

Sur PC, la position est simulée ou saisie manuellement.
Sur mobile, ce module pourrait se connecter à un GPS réel.
"""

import math
import time
import logging
import json
import os
from typing import Optional, Tuple, List, Dict, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Fichier des lieux sauvegardés
PLACES_FILE = os.path.join(os.path.dirname(__file__), "saved_places.json")


@dataclass
class GeoPoint:
    """Coordonnée GPS (latitude, longitude)."""
    lat: float
    lon: float
    name: str = ""

    def distance_to(self, other: "GeoPoint") -> float:
        """Distance en mètres via formule de Haversine."""
        R    = 6371000   # Rayon Terre en mètres
        dlat = math.radians(other.lat - self.lat)
        dlon = math.radians(other.lon - self.lon)
        a    = (math.sin(dlat/2)**2 +
                math.cos(math.radians(self.lat)) *
                math.cos(math.radians(other.lat)) *
                math.sin(dlon/2)**2)
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

    def bearing_to(self, other: "GeoPoint") -> float:
        """Angle de cap vers l'autre point (0° = Nord, 90° = Est)."""
        dlon  = math.radians(other.lon - self.lon)
        lat1  = math.radians(self.lat)
        lat2  = math.radians(other.lat)
        x     = math.sin(dlon) * math.cos(lat2)
        y     = (math.cos(lat1) * math.sin(lat2) -
                 math.sin(lat1) * math.cos(lat2) * math.cos(dlon))
        angle = math.degrees(math.atan2(x, y))
        return (angle + 360) % 360


# Lieux simulés pour tests sur PC (Casablanca, Maroc)
SIMULATED_PLACES = {
    "Maison":          GeoPoint(33.5731, -7.5898, "Maison"),
    "Pharmacie":       GeoPoint(33.5750, -7.5910, "Pharmacie"),
    "Supermarché":     GeoPoint(33.5720, -7.5880, "Supermarché"),
    "Hôpital":         GeoPoint(33.5800, -7.5950, "Hôpital"),
    "École":           GeoPoint(33.5740, -7.5870, "École"),
    "Mosquée":         GeoPoint(33.5760, -7.5900, "Mosquée"),
    "Gare":            GeoPoint(33.5900, -7.5800, "Gare"),
    "Parc":            GeoPoint(33.5710, -7.5920, "Parc"),
}


class NavigationModule:
    """
    Module de navigation GPS avec simulation sur PC.

    Fournit des indications vocales de direction à partir
    d'une position simulée ou réelle.
    """

    def __init__(self,
                 on_instruction: Optional[Callable] = None,
                 arrival_radius: float = 20.0,
                 guidance_interval: float = 10.0):
        """
        Args:
            on_instruction:    Callback(text: str) pour les indications vocales.
            arrival_radius:    Distance (m) pour considérer qu'on est arrivé.
            guidance_interval: Délai entre deux indications répétées (s).
        """
        self.on_instruction   = on_instruction
        self.arrival_radius   = arrival_radius
        self.guidance_interval= guidance_interval

        # Position actuelle (simulée)
        self._current: Optional[GeoPoint] = GeoPoint(33.5731, -7.5898, "Départ")
        # Destination
        self._destination: Optional[GeoPoint] = None
        # Cap actuel du téléphone/utilisateur (0 = Nord)
        self._heading: float = 0.0
        # Navigation active
        self._active  = False
        self._arrived = False

        self._last_instruction = 0.0
        self._history: List[GeoPoint] = []

        self._load_saved_places()

    # ------------------------------------------------------------------ #
    #  Navigation                                                           #
    # ------------------------------------------------------------------ #

    def set_destination(self, destination: GeoPoint) -> str:
        """
        Définit la destination et démarre la navigation.

        Args:
            destination: Point GPS cible.

        Returns:
            Message vocal de confirmation.
        """
        self._destination = destination
        self._active      = True
        self._arrived     = False
        dist = self._current.distance_to(destination)
        msg  = (f"Navigation démarrée vers {destination.name}. "
                f"Distance estimée : {self._format_distance(dist)}.")
        logger.info(msg)
        if self.on_instruction:
            self.on_instruction(msg)
        return msg

    def set_destination_by_name(self, name: str) -> str:
        """
        Définit la destination par nom (depuis les lieux simulés ou sauvegardés).

        Args:
            name: Nom du lieu (ex. "Pharmacie").

        Returns:
            Message vocal.
        """
        # Cherche dans les lieux simulés et sauvegardés
        all_places = {**SIMULATED_PLACES, **self._saved_places}
        # Recherche partielle insensible à la casse
        for place_name, point in all_places.items():
            if name.lower() in place_name.lower():
                return self.set_destination(point)
        msg = f"Lieu '{name}' introuvable. Lieux disponibles : {', '.join(all_places.keys())}."
        if self.on_instruction:
            self.on_instruction(msg)
        return msg

    def update(self) -> Optional[str]:
        """
        Met à jour la navigation et retourne une instruction si nécessaire.

        À appeler périodiquement (ex. toutes les secondes).

        Returns:
            Instruction vocale ou None.
        """
        if not self._active or not self._destination or not self._current:
            return None

        now  = time.time()
        dist = self._current.distance_to(self._destination)

        # Arrivée
        if dist <= self.arrival_radius:
            if not self._arrived:
                self._arrived = True
                self._active  = False
                msg = f"Vous êtes arrivé à {self._destination.name} !"
                if self.on_instruction:
                    self.on_instruction(msg)
                return msg
            return None

        # Instruction périodique
        if (now - self._last_instruction) < self.guidance_interval:
            return None

        self._last_instruction = now
        instruction = self._compute_instruction(dist)
        if self.on_instruction:
            self.on_instruction(instruction)
        return instruction

    def _compute_instruction(self, distance: float) -> str:
        """Calcule l'instruction vocale de direction."""
        bearing = self._current.bearing_to(self._destination)
        diff    = (bearing - self._heading + 360) % 360
        dist_str= self._format_distance(distance)

        if diff < 30 or diff > 330:
            direction = "Continuez tout droit"
        elif diff < 90:
            direction = "Tournez à droite"
        elif diff < 180:
            direction = "Faites demi-tour à droite"
        elif diff < 270:
            direction = "Faites demi-tour à gauche"
        else:
            direction = "Tournez à gauche"

        return f"{direction}. {dist_str} restants vers {self._destination.name}."

    def _format_distance(self, meters: float) -> str:
        """Formate une distance en texte naturel."""
        if meters < 50:
            return f"{int(meters)} mètres"
        elif meters < 1000:
            return f"{int(meters / 10) * 10} mètres"
        else:
            return f"{meters/1000:.1f} kilomètres"

    # ------------------------------------------------------------------ #
    #  Simulation GPS (sur PC)                                              #
    # ------------------------------------------------------------------ #

    def simulate_move(self, direction: str, meters: float = 10) -> None:
        """
        Simule un déplacement dans une direction (pour tests sur PC).

        Args:
            direction: "nord", "sud", "est", "ouest".
            meters:    Distance à simuler.
        """
        if not self._current:
            return

        # 1° latitude ≈ 111,320 m
        delta_lat = meters / 111320
        delta_lon = meters / (111320 * math.cos(math.radians(self._current.lat)))

        moves = {
            "nord":  (delta_lat,  0),
            "sud":   (-delta_lat, 0),
            "est":   (0,  delta_lon),
            "ouest": (0, -delta_lon),
        }
        dlat, dlon = moves.get(direction.lower(), (0, 0))
        self._current = GeoPoint(
            self._current.lat + dlat,
            self._current.lon + dlon,
            "Position simulée"
        )
        self._history.append(self._current)
        logger.debug(f"Position simulée : {self._current.lat:.5f}, {self._current.lon:.5f}")

    def set_heading(self, heading: float) -> None:
        """Définit la direction actuelle de l'utilisateur (0–360°)."""
        self._heading = heading % 360

    def set_position(self, lat: float, lon: float, name: str = "") -> None:
        """Définit manuellement la position courante."""
        self._current = GeoPoint(lat, lon, name)
        logger.info(f"Position définie : {lat:.5f}, {lon:.5f}")

    # ------------------------------------------------------------------ #
    #  Gestion des lieux sauvegardés                                        #
    # ------------------------------------------------------------------ #

    def _load_saved_places(self) -> None:
        """Charge les lieux sauvegardés depuis le fichier JSON."""
        self._saved_places: Dict[str, GeoPoint] = {}
        if os.path.isfile(PLACES_FILE):
            try:
                with open(PLACES_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for name, coords in data.items():
                    self._saved_places[name] = GeoPoint(
                        coords["lat"], coords["lon"], name
                    )
                logger.info(f"{len(self._saved_places)} lieu(x) sauvegardé(s) chargé(s).")
            except Exception as e:
                logger.error(f"Erreur chargement lieux : {e}")

    def save_current_as(self, name: str) -> str:
        """Sauvegarde la position actuelle sous un nom."""
        if not self._current:
            return "Position inconnue."
        self._saved_places[name] = GeoPoint(self._current.lat, self._current.lon, name)
        try:
            data = {n: {"lat": p.lat, "lon": p.lon}
                    for n, p in self._saved_places.items()}
            with open(PLACES_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            msg = f"Position sauvegardée sous le nom : {name}."
            if self.on_instruction:
                self.on_instruction(msg)
            return msg
        except Exception as e:
            return f"Erreur sauvegarde : {e}"

    def list_places(self) -> List[str]:
        """Retourne tous les lieux disponibles."""
        all_places = list(SIMULATED_PLACES.keys()) + list(self._saved_places.keys())
        return sorted(set(all_places))

    def get_status(self) -> str:
        """Retourne un résumé vocal de l'état de la navigation."""
        if not self._active:
            return "Navigation inactive."
        if not self._destination:
            return "Aucune destination définie."
        dist = self._current.distance_to(self._destination)
        return (f"Navigation vers {self._destination.name}. "
                f"{self._format_distance(dist)} restants.")

    # ------------------------------------------------------------------ #
    #  Bouton d'urgence                                                     #
    # ------------------------------------------------------------------ #

    def emergency_alert(self) -> str:
        """
        Génère une alerte d'urgence avec la position actuelle.
        Simulation sur PC : affiche les coordonnées et un message.

        Returns:
            Texte de l'alerte d'urgence.
        """
        pos = self._current
        if pos:
            msg = (f"ALERTE URGENCE ! Position : latitude {pos.lat:.4f}, "
                   f"longitude {pos.lon:.4f}. "
                   f"Veuillez envoyer des secours à cette position.")
        else:
            msg = "ALERTE URGENCE ! Position inconnue. Appelez le 15 ou le 112."

        logger.warning(f"[URGENCE] {msg}")
        if self.on_instruction:
            self.on_instruction(msg)
        return msg

    @property
    def current_position(self) -> Optional[GeoPoint]:
        return self._current

    @property
    def is_navigating(self) -> bool:
        return self._active
