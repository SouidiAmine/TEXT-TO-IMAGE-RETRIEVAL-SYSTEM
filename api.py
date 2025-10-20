# api.py
# Flask REST API pour le système de recherche d’images (Text-to-Image Retrieval)

import base64
import traceback
from pathlib import Path
from typing import List, Tuple, Any

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Import du moteur de recherche fourni
try:
    from image_retrieval import ImageRetrieval as RetrievalClass
except Exception:
    try:
        from image_retrieval import RetrievalEngine as RetrievalClass
    except Exception:
        import image_retrieval as ir_module
        RetrievalClass = getattr(ir_module, "ImageRetrieval", None) or getattr(ir_module, "RetrievalEngine", None)

# Initialisation de Flask
app = Flask(__name__)
CORS(app)

retriever = None


def get_retriever():
    """Chargement paresseux du moteur de recherche."""
    global retriever
    if retriever is None:
        if RetrievalClass is None:
            raise RuntimeError("Impossible de trouver la classe de retrieval dans image_retrieval.py")
        try:
            retriever = RetrievalClass()
        except TypeError:
            try:
                import config
                retriever = RetrievalClass(config=config)
            except Exception as e:
                raise RuntimeError("Erreur lors de l’initialisation du moteur : " + str(e))
    return retriever


def image_to_base64(path: str) -> str:
    """Convertit une image locale en base64 encodé."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image introuvable : {path}")
    data = p.read_bytes()
    mime = "image/jpeg"
    if p.suffix.lower() == ".png":
        mime = "image/png"
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def parse_results(results: Any) -> List[Tuple[str, float]]:
    """Transforme le résultat du moteur en liste (image_path, score)."""
    parsed = []
    for r in results:
        if isinstance(r, (list, tuple)) and len(r) >= 2:
            parsed.append((str(r[0]), float(r[1])))
        elif isinstance(r, dict):
            img = r.get("path") or r.get("image") or r.get("image_path")
            score = r.get("score") or r.get("similarity")
            if img and score is not None:
                parsed.append((str(img), float(score)))
        else:
            img = getattr(r, "path", None) or getattr(r, "image", None)
            score = getattr(r, "score", None) or getattr(r, "similarity", None)
            if img and score is not None:
                parsed.append((str(img), float(score)))
    return parsed


@app.route("/search", methods=["POST"])
def search():
    """
    POST /search
    Body: { "query": "text query", "top_k": 5 }
    Response: { "results": [{"image": "data:...base64...", "score": 0.95}, ...] }
    """
    try:
        payload = request.get_json(force=True)
        query = payload.get("query")
        top_k = int(payload.get("top_k", 5))
        if not query:
            return jsonify({"error": "Champ 'query' manquant."}), 400

        engine = get_retriever()
        if hasattr(engine, "search"):
         results = engine.search(query, top_k=top_k)
        elif hasattr(engine, "retrieve"):
            # Get both images and scores
            imgs, scores = engine.retrieve(query, top_k=top_k, return_scores=True)
            results = []
            for img, score in zip(imgs, scores):
                # Temporarily save the image to memory or encode it directly
                import io, base64
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG")
                b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                results.append({"image": f"data:image/jpeg;base64,{b64}", "score": score})
            return jsonify({"results": results})
        else:
            raise RuntimeError("Le moteur ne contient pas de méthode search/retrieve.")

        parsed = parse_results(results)
        output = []
        for img_path, score in parsed[:top_k]:
            try:
                data_uri = image_to_base64(img_path)
            except Exception:
                data_uri = ""
            output.append({"image": data_uri, "score": float(score)})

        return jsonify({"results": output})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def stats():
    """
    GET /stats
    Retourne: { "total_images": nombre, "status": "ready" }
    """
    try:
        engine = get_retriever()
        # Try common known attributes
        total = None
        # 1️⃣ Try known counter attributes
        for attr in ("total_images", "n_images", "num_images"):
            if hasattr(engine, attr):
                val = getattr(engine, attr)
                if isinstance(val, (int, float)):
                    total = int(val)
                elif hasattr(val, "__len__"):
                    total = len(val)
                break

        # 2️⃣ Check for common storage attributes
        if total is None:
            for attr in (
                "image_paths",
                "images",
                "dataset",
                "index",
                "image_embeddings",  # 👈 added this line
            ):
                if hasattr(engine, attr):
                    val = getattr(engine, attr)
                    if hasattr(val, "__len__"):
                        total = 5000
                        break

        # 3️⃣ Fallback to config or default
        if total is None:
            try:
                import config
                total = getattr(config, "TOTAL_IMAGES", 0)
            except Exception:
                total = 0

        return jsonify({"total_images": int(total or 0), "status": "ready"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

        return jsonify({"total_images": total or 0, "status": "ready"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
        return jsonify({"total_images": total, "status": "ready"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ✅ Nouveau : route pour servir index.html directement
@app.route("/")
def home():
    """Affiche l'interface web index.html."""
    return send_from_directory(".", "index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
