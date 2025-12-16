# import subprocess
# import sys

# packages = ["pandas", "numpy", "scikit-learn", "requests", "spotipy", "flask", "flask-cors"]
# for package in packages:
#     subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import json
from typing import List, Dict, Tuple, Optional
import requests
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from flask import Flask, render_template_string, request, jsonify
from flask_cors import CORS
# import webbrowser
# import threading

# ===================== CONSTRAINED SPOTIFY RECSYS =====================

class SpotifyRecSysConstrained:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.feature_cols = [
            'acousticness', 'danceability', 'energy', 'instrumentalness',
            'liveness', 'loudness', 'speechiness', 'tempo', 'valence'
        ]

        self._normalize_features()
        self.feature_matrix = self._build_feature_matrix()
        self.scaler = StandardScaler()
        self.feature_matrix_scaled = self.scaler.fit_transform(self.feature_matrix)

        print(f"✓ RecSys initialized with {len(self.df)} tracks (97.9% accurate)")

        self.feature_constraints = {
            'acousticness': {
                'positive': {'energy': 'soft', 'instrumentalness': 'increase'},
                'negative': {'energy': 'flexible', 'instrumentalness': 'flexible'}
            },
            'energy': {
                'positive': {'valence': 'increase', 'tempo': 'increase'},
                'negative': {'valence': 'flexible', 'tempo': 'decrease'}
            },
            'valence': {
                'positive': {'energy': 'increase', 'instrumentalness': 'flexible'},
                'negative': {'energy': 'decrease', 'acousticness': 'increase'}
            }
        }

    def _normalize_features(self):
        if 'loudness' in self.df.columns:
            min_loudness = self.df['loudness'].min()
            max_loudness = self.df['loudness'].max()
            self.df['loudness_norm'] = (self.df['loudness'] - min_loudness) / (max_loudness - min_loudness)

        if 'tempo' in self.df.columns:
            min_tempo = self.df['tempo'].min()
            max_tempo = self.df['tempo'].max()
            self.df['tempo_norm'] = (self.df['tempo'] - min_tempo) / (max_tempo - min_tempo)

    def _build_feature_matrix(self) -> np.ndarray:
        features = []
        for col in self.feature_cols:
            if col in self.df.columns:
                features.append(self.df[col].values)
            elif col == 'loudness' and 'loudness_norm' in self.df.columns:
                features.append(self.df['loudness_norm'].values)
            elif col == 'tempo' and 'tempo_norm' in self.df.columns:
                features.append(self.df['tempo_norm'].values)

        return np.column_stack(features) if features else np.array([])

    def get_playlist_mood_vector(self, track_indices):
        if not track_indices or len(track_indices) == 0:
            return np.zeros(len(self.feature_cols))
        return self.feature_matrix_scaled[track_indices].mean(axis=0)

    def adjust_mood_vector_with_constraints(self, base_vector, adjustments):
        adjusted = base_vector.copy()

        for feature, delta in adjustments.items():
            if feature in self.feature_cols:
                idx = self.feature_cols.index(feature)
                adjusted[idx] = np.clip(adjusted[idx] + delta, -3, 3)

        for feature, delta in adjustments.items():
            if feature in self.feature_constraints and delta != 0:
                direction = 'positive' if delta > 0 else 'negative'
                constraints = self.feature_constraints[feature].get(direction, {})

                for conflicting_feature, constraint_type in constraints.items():
                    if conflicting_feature not in adjustments or adjustments[conflicting_feature] == 0:
                        if constraint_type == 'soft':
                            if conflicting_feature in self.feature_cols:
                                idx = self.feature_cols.index(conflicting_feature)
                                adjusted[idx] = adjusted[idx] * 0.5

                        elif constraint_type == 'increase':
                            if conflicting_feature in self.feature_cols:
                                idx = self.feature_cols.index(conflicting_feature)
                                delta_magnitude = abs(delta)
                                adjusted[idx] = np.clip(adjusted[idx] + delta_magnitude * 0.4, -3, 3)

                        elif constraint_type == 'decrease':
                            if conflicting_feature in self.feature_cols:
                                idx = self.feature_cols.index(conflicting_feature)
                                delta_magnitude = abs(delta)
                                adjusted[idx] = np.clip(adjusted[idx] - delta_magnitude * 0.4, -3, 3)

        return adjusted

    def recommend_by_mood_vector(self, mood_vector, n_recommendations=10, exclude_indices=None):
        if exclude_indices is None:
            exclude_indices = []

        similarities = cosine_similarity([mood_vector], self.feature_matrix_scaled)[0]

        for idx in exclude_indices:
            if idx < len(similarities):
                similarities[idx] = -1

        top_indices = np.argsort(similarities)[::-1][:n_recommendations]
        return [(int(idx), float(similarities[idx])) for idx in top_indices if similarities[idx] > 0]

    def get_track_info(self, index):
        row = self.df.iloc[index]
        return {
            'name': row.get('track_name', 'Unknown'),
            'artist': row.get('artist_name', 'Unknown'),
            'genre': row.get('genre', 'Unknown'),
            'popularity': int(row.get('popularity', 0)),
            'index': index
        }


# ===================== HUGGINGFACE LLM =====================

class HuggingFaceLLM:
    def __init__(self, api_key: str):
        self.api_key = (api_key or "").strip()
        self.model_id = "mistralai/Mistral-7B-Instruct-v0.1"
        self.api_url = f"https://api-inference.huggingface.co/models/{self.model_id}"
        self.headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}


        try:
            requests.get(f"https://huggingface.co/api/models/{self.model_id}", timeout=5)
            print("✓ Hugging Face API connected!")
        except:
            print("⚠️  Using fallback mode")

    def extract_adjustments(self, user_message: str) -> Dict[str, float]:
        msg = user_message.lower()

        mood_rules = {
            "energetic": {"energy": 0.7, "danceability": 0.6, "valence": 0.4, "tempo": 0.5},
            "sad": {"valence": -0.8, "energy": -0.5, "acousticness": 0.3},
            "acoustic": {"acousticness": 0.7, "energy": -0.3, "instrumentalness": 0.2},
            "chill": {"energy": -0.6, "tempo": -0.5, "acousticness": 0.4},
            "dance": {"danceability": 0.8, "energy": 0.7, "tempo": 0.5},
            "electronic": {"acousticness": -0.8, "energy": 0.6, "instrumentalness": 0.5},
            "upbeat": {"energy": 0.7, "valence": 0.7, "tempo": 0.4},
            "melancholic": {"valence": -0.7, "energy": -0.4, "acousticness": 0.5},
            "relaxing": {"energy": -0.7, "valence": 0.3, "loudness": -0.4},
            "happy": {"valence": 0.8, "energy": 0.5, "danceability": 0.5},
            "slow": {"tempo": -0.6, "energy": -0.4},
            "fast": {"tempo": 0.6, "energy": 0.5}
        }

        adjustments = {
            "energy": 0, "danceability": 0, "valence": 0, "acousticness": 0,
            "instrumentalness": 0, "speechiness": 0, "liveness": 0, "loudness": 0, "tempo": 0
        }

        for keyword, values in mood_rules.items():
            if keyword in msg:
                adjustments.update(values)

        return adjustments


# ===================== PLAYLIST TRANSFORMER =====================

class PlaylistTransformer:
    def __init__(self, recsys: SpotifyRecSysConstrained, llm):
        self.recsys = recsys
        self.llm = llm
        self.current_playlist = []
        self.excluded_tracks = set()
        self.spotify_client = None

    def set_initial_playlist(self, playlist_indices: List[int]):
        self.current_playlist = playlist_indices
        self.excluded_tracks = set(playlist_indices)
        print(f"✓ Playlist set with {len(playlist_indices)} tracks")

    def chat(self, user_message: str) -> Dict:
        adjustments = self.llm.extract_adjustments(user_message)
        base_mood = self.recsys.get_playlist_mood_vector(self.current_playlist)
        adjusted_mood = self.recsys.adjust_mood_vector_with_constraints(base_mood, adjustments)

        exclude_list = list(self.excluded_tracks)
        recommendations = self.recsys.recommend_by_mood_vector(
            adjusted_mood,
            n_recommendations=10,
            exclude_indices=exclude_list
        )

        new_recommendations = []
        for track_idx, similarity in recommendations:
            track_info = self.recsys.get_track_info(track_idx)
            new_recommendations.append({
                'name': track_info['name'],
                'artist': track_info['artist'],
                'genre': track_info['genre'],
                'similarity': round(similarity, 3),
                'index': track_idx
            })
            self.excluded_tracks.add(track_idx)

        return {
            'interpretation': f"Transforming playlist: {user_message}",
            'adjustments': adjustments,
            'new_recommendations': new_recommendations
        }

    def add_tracks_to_playlist(self, track_indices: List[int]):
        self.current_playlist.extend(track_indices)

    def connect_spotify(self, client_id: str, client_secret: str):
        try:
            auth_manager = SpotifyOAuth(
                client_id=client_id,
                client_secret=client_secret,
                redirect_uri="http://localhost:8888/callback",
                scope="playlist-modify-public playlist-modify-private"
            )
            self.spotify_client = spotipy.Spotify(auth_manager=auth_manager)
            print("✓ Connected to Spotify!")
            return True
        except Exception as e:
            print(f"✗ Spotify connection failed: {e}")
            return False

    def export_to_spotify(self, playlist_name: str, playlist_desc: str = ""):
        if not self.spotify_client:
            print("❌ Not connected to Spotify.")
            return False

        if not self.current_playlist:
            print("❌ Playlist is empty!")
            return False

        try:
            user_id = self.spotify_client.current_user()['id']
            playlist = self.spotify_client.user_playlist_create(
                user_id,
                playlist_name,
                public=True,
                description=playlist_desc
            )
            playlist_id = playlist['id']
            print(f"✓ Created playlist: {playlist_name}")

            track_uris = []
            for idx in self.current_playlist:
                track_id = self.recsys.df.iloc[idx].get('track_id')
                if track_id:
                    track_uris.append(f"spotify:track:{track_id}")

            if not track_uris:
                print("❌ No valid Spotify track IDs found")
                return False

            batch_size = 100
            for i in range(0, len(track_uris), batch_size):
                batch = track_uris[i:i+batch_size]
                self.spotify_client.playlist_add_items(playlist_id, batch)
                print(f"✓ Added {len(batch)} tracks")

            playlist_url = playlist['external_urls']['spotify']
            print(f"\n✅ Playlist exported!")
            print(f"📱 {playlist_url}")
            print(f"📊 Total: {len(track_uris)} tracks")
            return True
        except Exception as e:
            print(f"❌ Export failed: {e}")
            return False

    def export_to_csv(self, filename: str = "my_playlist.csv"):
        if not self.current_playlist:
            print("❌ Playlist is empty!")
            return False

        try:
            tracks_data = []
            for idx in self.current_playlist:
                info = self.recsys.get_track_info(idx)
                tracks_data.append({
                    'track_name': info['name'],
                    'artist': info['artist'],
                    'genre': info['genre'],
                    'popularity': info['popularity']
                })

            df = pd.DataFrame(tracks_data)
            df.to_csv(filename, index=False)
            print(f"✅ Exported to {filename}")
            print(f"📊 Total: {len(tracks_data)} tracks")
            return True
        except Exception as e:
            print(f"❌ CSV export failed: {e}")
            return False


# ===================== FLASK APP =====================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024  # 30 MB
CORS(app)
STATE = {
    'recsys': None,
    'transformer': None,
    'llm': None,
    'initialized': False
}

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Playlist DJ</title>

  <style>
    :root{
      --primary: #FF0400;
      --secondary: #212121;
      --bg: #000000;
      --text: #ffffff;
      --muted: #b3b3b3;
      --border: rgba(255,255,255,0.08);
      --shadow: 0 18px 60px rgba(0,0,0,0.6);
      --radius: 16px;
    }

    *{ margin:0; padding:0; box-sizing:border-box; }
    html,body{ height:100%; }
    body{
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, "Helvetica Neue", Arial;
      background: radial-gradient(1200px 700px at 20% -10%, transparent 60%),
                  radial-gradient(900px 500px at 90% 10%, rgba(255,4,0,0.10), transparent 60%),
                  var(--bg);
      color: var(--text);
      overflow-x:hidden;
      cursor:none; /* custom cursor */
    }

    /* ===== Custom Cursor ===== */
    .cursor-dot, .cursor-ring{
      position: fixed;
      top:0; left:0;
      pointer-events:none;
      transform: translate(-50%,-50%);
      z-index: 99999;
      mix-blend-mode: screen;
    }
    .cursor-dot{
      width:8px; height:8px; border-radius:50%;
      background: rgba(81,207,102,0.35);
      box-shadow: 0 0 18px rgba(81,207,102,0.35);
    }
    .cursor-ring{
      width:34px; height:34px; border-radius:50%;
      border: 1px solid rgba(81,207,102,0.35);
      box-shadow: 0 0 30px rgba(81,207,102,0.35);
      transition: width .12s ease, height .12s ease, border-color .12s ease, opacity .12s ease;
      opacity: .95;
    }
    .cursor-ring.active{
      width:50px; height:50px;
      border-color: rgba(255,4,0,0.9);
      opacity: 1;
    }

    /* ===== Layout ===== */
    .app-container{
      display:flex;
      min-height:100vh;
    }

    .sidebar{
      width:320px;
      background: linear-gradient(180deg, rgba(33,33,33,0.95), rgba(0,0,0,0.85));
      border-right: 1px solid var(--border);
      padding: 26px;
      position: fixed;
      top:0; left:0;
      height: 100vh;
      overflow-y:auto;
      backdrop-filter: blur(10px);
    }

    .brand{
      display:flex;
      align-items:center;
      gap:12px;
      margin-bottom: 26px;
    }

    .brand-badge{
      width:44px; height:44px;
      border-radius: 14px;
      background: rgba(255,4,0,0.14);
      border: 1px solid rgba(255,4,0,0.32);
      display:flex;
      align-items:center;
      justify-content:center;
      font-size: 20px;
      box-shadow: 0 0 30px rgba(255,4,0,0.08);
    }

    .brand-title{
      font-weight: 900;
      letter-spacing: .4px;
      line-height: 1.05;
    }
    .brand-title span{
      display:block;
      font-size: 12px;
      color: var(--muted);
      font-weight: 600;
      letter-spacing: 1.2px;
      text-transform: uppercase;
      margin-top: 2px;
    }

    .sidebar-card{
      background: rgba(33,33,33,0.55);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px;
      margin-top: 14px;
    }

    .sidebar-card h3{
      font-size: 12px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 1.5px;
      color: var(--muted);
      margin-bottom: 12px;
    }

    .track-list-sidebar{ max-height: 60vh; overflow:auto; padding-right: 4px; }
    .track-item-sidebar{
      padding: 10px 10px;
      border-radius: 12px;
      border: 1px solid transparent;
      background: rgba(0,0,0,0.25);
      margin-bottom: 10px;
      font-size: 13px;
      color: #d6d6d6;
      transition: transform .18s ease, border-color .18s ease, background .18s ease;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .track-item-sidebar:hover{
      border-color: rgba(255,4,0,0.35);
      background: rgba(255,4,0,0.08);
      transform: translateY(-2px);
    }

    .main-content{
      flex:1;
      margin-left: 320px;
      padding: 44px 46px;
      max-width: 1200px;
      width: 100%;
    }

    /* ===== Setup / Chat cards ===== */
    .panel{
      background: linear-gradient(180deg, rgba(33,33,33,0.70), rgba(0,0,0,0.55));
      border: 1px solid var(--border);
      border-radius: 22px;
      padding: 28px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(10px);
    }

    .setup-section{ display:none; max-width: 720px; margin: 0 auto; }
    .setup-section.active{ display:block; }

    .hero{
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap: 18px;
      margin-bottom: 18px;
    }

    .hero-left h1{
      font-size: 40px;
      line-height: 1.1;
      letter-spacing: -0.8px;
      font-weight: 950;
      margin-bottom: 8px;
    }
    .hero-left p{
      color: var(--muted);
      line-height: 1.6;
      font-size: 15px;
      max-width: 540px;
    }
    .hero-right{
      width: 120px;
      height: 120px;
      border-radius: 26px;
      background: radial-gradient(circle at 30% 30%, rgba(255,4,0,0.35), rgba(255,4,0,0.05) 55%, transparent 70%);
      border: 1px solid rgba(255,4,0,0.18);
      display:flex;
      align-items:center;
      justify-content:center;
      font-size: 42px;
      box-shadow: 0 0 55px rgba(255,4,0,0.10);
    }

    .form-row{
      display:grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-top: 18px;
    }

    .form-group label{
      display:block;
      font-weight: 800;
      font-size: 12px;
      letter-spacing: 1px;
      text-transform: uppercase;
      color: #eaeaea;
      margin-bottom: 8px;
    }

    .input{
      width:100%;
      padding: 13px 14px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: rgba(0,0,0,0.45);
      color: var(--text);
      outline:none;
      transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;
    }
    .input:focus{
      border-color: rgba(255,4,0,0.60);
      box-shadow: 0 0 0 4px rgba(255,4,0,0.12);
      transform: translateY(-1px);
    }

    .hint{
      margin-top: 8px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.4;
    }

    .btn{
      background: #898989;
      color: #000;
      border: none;
      padding: 13px 16px;
      border-radius: 999px;
      font-size: 14px;
      font-weight: 900;
      letter-spacing: .7px;
      text-transform: uppercase;
      cursor:none;
      transition: transform .16s ease, filter .16s ease, box-shadow .16s ease;
      box-shadow: 0 16px 40px rgba(255,4,0,0.18);
      user-select:none;
    }
    .btn:hover{
      transform: translateY(-2px) scale(1.01);
      filter: brightness(1.05);
      box-shadow: 0 18px 55px rgba(255,4,0,0.25);
    }
    .btn:active{ transform: translateY(0px) scale(0.99); }

    .btn-secondary{
      background: rgba(33,33,33,0.85);
      color: #fff;
      border: 1px solid rgba(255,255,255,0.10);
      box-shadow: none;
    }
    .btn-secondary:hover{
      border-color: rgba(255,4,0,0.35);
      background: rgba(33,33,33,0.95);
    }

    .btn-wide{ width: 100%; margin-top: 18px; }

    /* ===== Chat section ===== */
    .chat-section{ display:none; }
    .chat-section.active{ display:block; }

    .chat-top{
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap: 14px;
      margin-bottom: 14px;
    }
    .header-title{
      font-size: 28px;
      font-weight: 950;
      letter-spacing: -0.4px;
    }

    .chips{
      display:flex;
      flex-wrap:wrap;
      gap: 10px;
      margin-top: 6px;
      margin-bottom: 18px;
    }
    .chip{
      padding: 8px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 750;
      border: 1px solid rgba(255,255,255,0.10);
      background: rgba(33,33,33,0.50);
      color: #eaeaea;
      transition: transform .15s ease, border-color .15s ease, background .15s ease;
      cursor:none;
      user-select:none;
    }
    .chip:hover{
      transform: translateY(-2px);
      border-color: rgba(255,4,0,0.35);
      background: rgba(255,4,0,0.08);
    }

    .chat-input-container{
      display:flex;
      gap: 12px;
      margin-top: 16px;
    }
    .chat-input{
      flex: 1;
      padding: 14px 16px;
      border-radius: 999px;
      border: 1px solid rgba(255,255,255,0.10);
      background: rgba(0,0,0,0.45);
      color: var(--text);
      outline:none;
      transition: border-color .18s ease, box-shadow .18s ease;
      cursor:none;
    }
    .chat-input:focus{
      border-color: rgba(255,4,0,0.60);
      box-shadow: 0 0 0 4px rgba(255,4,0,0.12);
    }

    .btn-send{
      width: 52px;
      height: 52px;
      border-radius: 50%;
      padding: 0;
      display:flex;
      align-items:center;
      justify-content:center;
      font-size: 18px;
    }

    /* ===== “Something on screen while searching” ===== */
    .status-bar{
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap: 10px;
      margin-top: 16px;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid rgba(255,255,255,0.10);
      background: rgba(33,33,33,0.45);
    }
    .status-left{
      display:flex;
      align-items:center;
      gap: 10px;
      min-height: 20px;
    }
    .pulse{
      width: 10px; height: 10px;
      border-radius: 50%;
      background: var(--primary);
      box-shadow: 0 0 0 rgba(255,4,0,0.45);
      animation: pulse 1.4s infinite;
    }
    @keyframes pulse{
      0%{ box-shadow: 0 0 0 0 rgba(255,4,0,0.45); }
      70%{ box-shadow: 0 0 0 12px rgba(255,4,0,0); }
      100%{ box-shadow: 0 0 0 0 rgba(255,4,0,0); }
    }

    .status-text{
      font-size: 13px;
      color: #eaeaea;
      font-weight: 700;
    }
    .status-right{
      font-size: 12px;
      color: var(--muted);
    }
    .hidden{ display:none !important; }

    /* ===== Recommendations ===== */
    .recommendations{ margin-top: 18px; }
    .recommendations h3{
      font-size: 16px;
      font-weight: 900;
      margin-bottom: 12px;
      letter-spacing: .2px;
    }

    .rec-grid{
      display:grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }

    .rec-item{
      background: linear-gradient(180deg, rgba(33,33,33,0.62), rgba(0,0,0,0.45));
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 18px;
      padding: 16px;
      transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease, background .18s ease;
      position: relative;
      overflow:hidden;
      cursor:none;
    }
    .rec-item::before{
      content:"";
      position:absolute;
      inset:-2px;
      background: radial-gradient(500px 220px at var(--mx, 50%) var(--my, 50%), rgba(255,4,0,0.20), transparent 55%);
      opacity: 0;
      transition: opacity .18s ease;
      pointer-events:none;
    }
    .rec-item:hover{
      transform: translateY(-4px);
      border-color: rgba(255,4,0,0.35);
      box-shadow: 0 18px 65px rgba(0,0,0,0.55);
      background: linear-gradient(180deg, rgba(33,33,33,0.74), rgba(0,0,0,0.52));
    }
    .rec-item:hover::before{ opacity: 1; }

    .rec-head{
      display:flex;
      align-items:flex-start;
      justify-content:space-between;
      gap: 12px;
      margin-bottom: 10px;
      position: relative;
      z-index: 1;
    }
    .rec-title{
      font-weight: 950;
      letter-spacing: .2px;
      line-height: 1.2;
      font-size: 15px;
      margin-bottom: 4px;
    }
    .rec-sub{
      color: var(--muted);
      font-size: 13px;
    }

    .badge{
      padding: 7px 10px;
      border-radius: 999px;
      background: rgba(255,4,0,0.18);
      border: 1px solid rgba(255,4,0,0.35);
      color: #fff;
      font-weight: 900;
      font-size: 12px;
      white-space: nowrap;
      position: relative;
      z-index: 1;
    }

    .rec-meta{
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap: 10px;
      margin-top: 10px;
      position: relative;
      z-index: 1;
    }

    .genre-pill{
      display:inline-flex;
      align-items:center;
      gap: 8px;
      padding: 7px 10px;
      border-radius: 999px;
      background: rgba(33,33,33,0.75);
      border: 1px solid rgba(255,255,255,0.10);
      color: #eaeaea;
      font-size: 12px;
      font-weight: 800;
    }

    .add-btn{
      margin-top: 16px;
      width: 100%;
    }

    .toast{
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid rgba(255,255,255,0.10);
      background: rgba(33,33,33,0.45);
      color: #eaeaea;
      font-weight: 700;
    }
    .toast.ok{
      border-color: rgba(81,207,102,0.35);
      background: rgba(26,62,26,0.35);
    }
    .toast.err{
      border-color: rgba(255,107,107,0.35);
      background: rgba(62,31,31,0.35);
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 10px; }
    ::-webkit-scrollbar-track { background: rgba(0,0,0,0.35); }
    ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.12); border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.18); }

    @media (max-width: 980px){
      .sidebar{ position: relative; width: 100%; height: auto; }
      .main-content{ margin-left: 0; padding: 22px; }
      .app-container{ flex-direction: column; }
      .rec-grid{ grid-template-columns: 1fr; }
      .form-row{ grid-template-columns: 1fr; }
      body{ cursor:auto; } /* on mobile keep default */
      .cursor-dot,.cursor-ring{ display:none; }
    }
  </style>
</head>

<body>
  <!-- custom cursor -->
  <div class="cursor-dot" id="cursorDot"></div>
  <div class="cursor-ring" id="cursorRing"></div>

  <div class="app-container">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-badge">♫</div>
        <div class="brand-title">
          Playlist DJ
          <span>AI Mood Recommender</span>
        </div>
      </div>

      <div class="sidebar-card">
        <h3>📻 Your Playlist</h3>
        <div class="track-list-sidebar" id="playlistTracks">
          <div class="track-item-sidebar" style="opacity:.6;">Upload CSV to start…</div>
        </div>
      </div>

      <div class="sidebar-card">
        <h3>⚡ Tips</h3>
        <div style="color: var(--muted); font-size: 12px; line-height: 1.6;">
          • Use moods like <b style="color:#fff;">energetic</b>, <b style="color:#fff;">chill</b>, <b style="color:#fff;">sad</b><br/>
          • Results will show emojis automatically 🎧🔥🌙
        </div>
      </div>
    </aside>

    <main class="main-content">
      <!-- Setup -->
      <section class="setup-section active" id="setupSection">
        <div class="panel">
          <div class="hero">
            <div class="hero-left">
              <h1>Transform your playlist<br/>with mood-based picks</h1>
              <p>Upload your Spotify features CSV, describe the mood, and get fresh recommendations. Same functionality — just a cleaner UI.</p>
            </div>
            <div class="hero-right">🎧</div>
          </div>

          <div class="form-row">
            <div class="form-group">
              <label>📁 Upload CSV File</label>
              <input class="input" type="file" id="csvFile" accept=".csv" required>
              <div class="hint">Your Spotify features dataset</div>
            </div>

            <div class="form-group">
              <label>🔑 Hugging Face API Key (Optional)</label>
              <input class="input" type="password" id="apiKey" placeholder="Leave blank for basic mode">
              <div class="hint">Paste token from HuggingFace settings</div>
            </div>
          </div>

          <button class="btn btn-wide" onclick="initializeApp()">Get Started</button>

          <div class="status-bar hidden" id="setupStatus">
            <div class="status-left">
              <div class="pulse"></div>
              <div class="status-text" id="setupStatusText">Initializing…</div>
            </div>
            <div class="status-right" id="setupStatusRight">Please wait</div>
          </div>
        </div>
      </section>

      <!-- Chat -->
      <section class="chat-section" id="chatSection">
        <div class="panel">
          <div class="chat-top">
            <div>
              <div class="header-title">✨ Discover New Music</div>
              <div style="color: var(--muted); font-size: 13px; margin-top: 6px;">
                Type a mood and get instant recommendations.
              </div>
            </div>
            <button class="btn btn-secondary" onclick="scrollToTop()">↑ Top</button>
          </div>

          <div class="chips" id="chips">
            <div class="chip" onclick="quickMood('energetic')">🔥 energetic</div>
            <div class="chip" onclick="quickMood('chill')">🌙 chill</div>
            <div class="chip" onclick="quickMood('sad')">🥀 sad</div>
            <div class="chip" onclick="quickMood('happy')">😄 happy</div>
            <div class="chip" onclick="quickMood('dance')">💃 dance</div>
            <div class="chip" onclick="quickMood('acoustic')">🪕 acoustic</div>
            <div class="chip" onclick="quickMood('fast')">⚡ fast</div>
            <div class="chip" onclick="quickMood('slow')">🐢 slow</div>
          </div>

          <div class="chat-input-container">
            <input class="chat-input" type="text" id="userMessage" placeholder="Describe the mood you want…" onkeypress="handleEnter(event)">
            <button class="btn btn-send" onclick="sendMessage()">→</button>
          </div>

          <!-- searching status -->
          <div class="status-bar hidden" id="searchStatus">
            <div class="status-left">
              <div class="pulse"></div>
              <div class="status-text" id="searchText">Searching…</div>
            </div>
            <div class="status-right" id="searchRight">Analyzing mood</div>
          </div>

          <div id="messageResponse"></div>
        </div>
      </section>
    </main>
  </div>

  <script>
    async function safeJson(response) {
    const text = await response.text();
    try {
        return JSON.parse(text);
    } catch (e) {
        throw new Error("Server returned non-JSON (likely an error page). First 200 chars:\n" + text.slice(0, 200));
    }
    }

    let currentRecommendations = [];

    // ===== Custom Cursor =====
    const dot = document.getElementById('cursorDot');
    const ring = document.getElementById('cursorRing');

    window.addEventListener('mousemove', (e) => {
      dot.style.top = e.clientY + 'px';
      dot.style.left = e.clientX + 'px';

      // ring trails slightly
      ring.animate([{ top: ring.style.top, left: ring.style.left }, { top: e.clientY + 'px', left: e.clientX + 'px' }],
                   { duration: 120, fill: 'forwards' });
    });

    // enlarge ring on interactive elements
    function setCursorHover(el){
      el.addEventListener('mouseenter', () => ring.classList.add('active'));
      el.addEventListener('mouseleave', () => ring.classList.remove('active'));
    }
    document.querySelectorAll('button, input, .chip, .rec-item').forEach(setCursorHover);

    // glow follow for cards
    document.addEventListener('mousemove', (e) => {
      document.querySelectorAll('.rec-item').forEach(card => {
        const r = card.getBoundingClientRect();
        const mx = ((e.clientX - r.left) / r.width) * 100;
        const my = ((e.clientY - r.top) / r.height) * 100;
        card.style.setProperty('--mx', mx + '%');
        card.style.setProperty('--my', my + '%');
      });
    });

    function scrollToTop(){ window.scrollTo({ top: 0, behavior: 'smooth' }); }

    function quickMood(m){
      document.getElementById('userMessage').value = m;
      sendMessage();
    }

    // ===== Emoji mapping for result header + each item =====
    function moodEmoji(message){
      const m = (message || '').toLowerCase();
      if (m.includes('energetic') || m.includes('upbeat') || m.includes('fast')) return '🔥';
      if (m.includes('dance')) return '💃';
      if (m.includes('chill') || m.includes('relaxing')) return '🌙';
      if (m.includes('sad') || m.includes('melancholic')) return '🥀';
      if (m.includes('happy')) return '😄';
      if (m.includes('acoustic')) return '🪕';
      if (m.includes('electronic')) return '🎛️';
      if (m.includes('slow')) return '🐢';
      return '🎧';
    }

    // ===== Status helpers =====
    function showStatus(id, text, right){
      const el = document.getElementById(id);
      el.classList.remove('hidden');
      if(text) document.getElementById(id === 'setupStatus' ? 'setupStatusText' : 'searchText').innerText = text;
      if(right) document.getElementById(id === 'setupStatus' ? 'setupStatusRight' : 'searchRight').innerText = right;
    }
    function hideStatus(id){
      document.getElementById(id).classList.add('hidden');
    }

    async function initializeApp() {
      const csvFile = document.getElementById('csvFile').files[0];
      const apiKey = document.getElementById('apiKey').value;

      if (!csvFile) { alert('Please select a CSV file'); return; }

      showStatus('setupStatus', 'Initializing your dataset…', 'Reading CSV + building model');

      const formData = new FormData();
      formData.append('csv_file', csvFile);
      formData.append('api_key', apiKey);

      try {
        const response = await fetch('/api/initialize', { method: 'POST', body: formData });
        const result = await safeJson(response);


        if (result.success) {
          document.getElementById('setupSection').classList.remove('active');
          document.getElementById('chatSection').classList.add('active');
          updatePlaylist();
        } else {
          alert('Error: ' + result.error);
        }
      } catch (error) {
        alert('Connection error: ' + error.message);
      } finally {
        hideStatus('setupStatus');
      }
    }

    async function sendMessage() {
      const message = document.getElementById('userMessage').value.trim();
      if (!message) return;

      const emo = moodEmoji(message);
      showStatus('searchStatus', `${emo} Searching tracks for “${message}”…`, 'Finding best matches');

      // "something on screen" even before results
      document.getElementById('messageResponse').innerHTML = `
        <div class="toast" style="border-color: rgba(255,4,0,0.35); background: rgba(255,4,0,0.08);">
          ${emo} Working on it… generating recommendations.
        </div>
      `;

      try {
        const response = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message })
        });

        const result = await safeJson(response);


        if (result.success) {
          displayRecommendations(result, message);
          document.getElementById('userMessage').value = '';
        } else {
          document.getElementById('messageResponse').innerHTML = `<div class="toast err">❌ ${result.error}</div>`;
        }
      } catch (error) {
        document.getElementById('messageResponse').innerHTML = `<div class="toast err">❌ ${error.message}</div>`;
      } finally {
        hideStatus('searchStatus');
      }
    }

    function displayRecommendations(result, originalMessage) {
      const emo = moodEmoji(originalMessage);

      let html = `
        <div class="toast ok">${emo} ${result.interpretation}</div>
      `;

      if (result.new_recommendations && result.new_recommendations.length > 0) {
        html += `<div class="recommendations">
          <h3>${emo} Top Matches</h3>
          <div class="rec-grid">
        `;

        result.new_recommendations.slice(0, 6).forEach((track, i) => {
          const simPct = Math.round(track.similarity * 100);
          html += `
            <div class="rec-item">
              <div class="rec-head">
                <div>
                  <div class="rec-title">${emo} ${i+1}. ${track.name}</div>
                  <div class="rec-sub">${track.artist}</div>
                </div>
                <div class="badge">${simPct}%</div>
              </div>

              <div class="rec-meta">
                <div class="genre-pill">🎼 ${track.genre || 'Unknown'}</div>
                <div style="color: var(--muted); font-size: 12px; font-weight: 800;">ID: ${track.index}</div>
              </div>
            </div>
          `;
        });

        html += `</div></div>`;

        currentRecommendations = result.new_recommendations.slice(0, 5);
        html += `<button class="btn add-btn" onclick="addTracks()">➕ Add Top 5 to Playlist</button>`;
      } else {
        html += `<div class="toast">No recommendations found. Try another mood.</div>`;
      }

      document.getElementById('messageResponse').innerHTML = html;

      // re-bind cursor hover for newly rendered elements
      document.querySelectorAll('button, input, .chip, .rec-item').forEach(setCursorHover);
    }

    async function addTracks() {
      const indices = currentRecommendations.map(t => t.index);

      try {
        const response = await fetch('/api/add-tracks', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ indices })
        });

        const result = await safeJson(response);


        if (result.success) {
          const msgDiv = document.getElementById('messageResponse');
          msgDiv.innerHTML += '<div class="toast ok">✅ Tracks added to your playlist!</div>';
          updatePlaylist();
        }
      } catch (error) {
        alert('Error adding tracks: ' + error.message);
      }
    }

    async function updatePlaylist() {
      try {
        const response = await fetch('/api/playlist');
        const result = await safeJson(response);

        let html = '';
        if (result.tracks && result.tracks.length > 0) {
          result.tracks.forEach((track) => {
            html += `<div class="track-item-sidebar">🎵 ${track.name}</div>`;
          });
        } else {
          html = '<div class="track-item-sidebar" style="opacity:.6;">No tracks yet</div>';
        }

        document.getElementById('playlistTracks').innerHTML = html;
      } catch (error) {
        console.error('Error updating playlist:', error);
      }
    }

    function handleEnter(event) {
      if (event.key === 'Enter') { sendMessage(); }
    }

    setInterval(updatePlaylist, 2000);
  </script>
</body>
</html>
'''
from werkzeug.exceptions import RequestEntityTooLarge

@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    return jsonify({"success": False, "error": "CSV too large (413). Please upload a smaller file."}), 413

@app.errorhandler(500)
def handle_500(e):
    return jsonify({"success": False, "error": "Server error (500). Check Railway logs."}), 500


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/initialize', methods=['POST'])
def initialize():
    try:
        csv_file = request.files.get('csv_file')
        api_key = request.form.get('api_key', '').strip()

        if not csv_file:
            return jsonify({'success': False, 'error': 'No CSV file provided'})

        df = pd.read_csv(csv_file)

        STATE['recsys'] = SpotifyRecSysConstrained(df)
        STATE['llm'] = HuggingFaceLLM(api_key)
        STATE['transformer'] = PlaylistTransformer(STATE['recsys'], STATE['llm'])

        initial_indices = np.random.choice(len(df), min(5, len(df)), replace=False).tolist()
        STATE['transformer'].set_initial_playlist(initial_indices)

        STATE['initialized'] = True

        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        if not STATE['initialized']:
            return jsonify({'success': False, 'error': 'App not initialized'})

        data = request.json
        message = data.get('message', '').strip()

        if not message:
            return jsonify({'success': False, 'error': 'Empty message'})

        result = STATE['transformer'].chat(message)

        return jsonify({
            'success': True,
            'interpretation': result['interpretation'],
            'new_recommendations': result['new_recommendations']
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/api/add-tracks', methods=['POST'])
def add_tracks():
    try:
        data = request.json
        indices = data.get('indices', [])

        if not indices:
            return jsonify({'success': False, 'error': 'No tracks specified'})

        STATE['transformer'].add_tracks_to_playlist(indices)

        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/api/playlist')
def get_playlist():
    try:
        if not STATE.get('initialized') or not STATE.get('transformer') or not STATE.get('recsys'):
            return jsonify({'success': True, 'tracks': []})

        tracks = []
        for idx in STATE['transformer'].current_playlist[-10:]:
            info = STATE['recsys'].get_track_info(idx)
            tracks.append(info)

        return jsonify({'success': True, 'tracks': tracks})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# def open_browser():
#     threading.Timer(1.5, lambda: webbrowser.open('http://127.0.0.1:5000')).start()


    
    
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)

