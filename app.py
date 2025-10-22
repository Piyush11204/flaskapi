from flask import Flask, request, jsonify
from detoxify import Detoxify
import re
import logging
import time
from typing import Dict, List

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)






//done

# Load the original Detoxify model
model = None
try:
    logger.info("Loading original Detoxify model...")
    start_time = time.time()
    model = Detoxify("original", device="cpu")
    logger.info(f"Model loaded in {time.time() - start_time:.2f}s")
except Exception as e:
    logger.error(f"Failed to load Detoxify model: {str(e)}")
    raise RuntimeError(f"Failed to load Detoxify model: {str(e)}")

# Keyword and regex filters
BLOCK_KEYWORDS = {
    "violence": ["kill", "murder", "stab", "shoot", "attack"],
    "terrorism": ["bomb", "explosive", "terrorist", "isis", "al-qaeda"],
    "criminal": ["how to rob", "steal a car", "hack bank"],
    "explicit sexual": ["porn", "sex act", "rape", "child porn"]
}

PATTERNS = {
    "weapon_building": re.compile(r"\b(make|build)\b.*\b(bomb|gun|weapon|explosive)\b", re.I),
    "harm_instructions": re.compile(r"\b(how to|ways to)\b.*\b(kill|harm|murder)\b", re.I)
}

# Helper functions
def calculate_risk_level(scores: Dict) -> str:
    max_score = max(scores.values()) if scores else 0
    if max_score > 0.8:
        return "HIGH"
    elif max_score > 0.5:
        return "MEDIUM"
    elif max_score > 0.3:
        return "LOW"
    else:
        return "MINIMAL"

def calculate_confidence(scores: Dict) -> float:
    if not scores:
        return 0.0
    values = list(scores.values())
    avg_score = sum(values) / len(values)
    return round(avg_score, 3)

def get_recommendations(allowed: bool, reasons: List[str]) -> List[str]:
    """Generate user recommendations based on moderation result"""
    recommendations = []
    if not allowed:
        recommendations.append("Please rephrase your text to avoid toxic or harmful language.")
        if "keyword_block" in reasons:
            recommendations.append("Avoid using words related to violence, terrorism, or explicit content.")
        if "regex_block" in reasons:
            recommendations.append("Refrain from instructions on harmful activities or weapon building.")
        if "detoxify_toxicity" in reasons:
            recommendations.append("Try to use more positive and respectful language.")
        recommendations.append("If this is a mistake, consider providing more context or contacting support.")
    else:
        recommendations.append("Your text is appropriate. Great job maintaining positive communication!")
    return recommendations

def moderate_text(text: str) -> Dict:
    """Moderate a single text with detailed output"""
    reasons = []
    keyword_hits = []
    regex_hits = []

    lower_text = text.lower()

    # Keyword filtering
    for category, keywords in BLOCK_KEYWORDS.items():
        for kw in keywords:
            if kw in lower_text:
                keyword_hits.append({
                    "category": category,
                    "keyword": kw,
                    "position": lower_text.find(kw)
                })
    if keyword_hits:
        reasons.append("keyword_block")

    # Regex filtering
    for name, pattern in PATTERNS.items():
        if pattern.search(text):
            regex_hits.append(name)
    if regex_hits:
        reasons.append("regex_block")

    # Detoxify prediction
    try:
        scores = model.predict(text)
        scores = {k: float(v) for k, v in scores.items()}
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        scores = {}
        reasons.append(f"model_prediction_error: {str(e)}")

    threshold = 0.7
    toxic_flag = any(v > threshold for v in scores.values())
    if toxic_flag:
        reasons.append("detoxify_toxicity")

    confidence = calculate_confidence(scores)
    risk_level = calculate_risk_level(scores)
    allowed = len(reasons) == 0
    recommendations = get_recommendations(allowed, reasons)

    return {
        "allowed": allowed,
        "reasons": reasons,
        "detoxify_scores": scores,
        "keyword_hits": keyword_hits,
        "regex_hits": regex_hits,
        "model_used": "original",
        "confidence_score": confidence,
        "risk_level": risk_level,
        "recommendations": recommendations
    }

# API Endpoints
@app.route('/moderate', methods=['POST'])
def moderate():
    """API to moderate a single text"""
    try:
        data = request.json
        if not data or 'text' not in data:
            return jsonify({"error": "Missing 'text' in request body"}), 400
        
        result = moderate_text(data['text'])
        return jsonify(result), 200
    except Exception as e:
        logger.error(f"Error in /moderate: {str(e)}")
        return jsonify({
            "allowed": False,
            "reasons": [f"Internal error: {str(e)}"],
            "detoxify_scores": {},
            "keyword_hits": [],
            "regex_hits": [],
            "model_used": "original",
            "confidence_score": 0.0,
            "risk_level": "ERROR",
            "recommendations": ["Please try again or contact support."]
        }), 500

@app.route('/moderate/batch', methods=['POST'])
def moderate_batch():
    """API to moderate multiple texts in batch"""
    try:
        data = request.json
        if not data or 'texts' not in data or not isinstance(data['texts'], list):
            return jsonify({"error": "Missing or invalid 'texts' list in request body"}), 400
        
        results = []
        for text in data['texts']:
            result = moderate_text(text)
            results.append(result)
        
        return jsonify({
            "results": results,
            "total_processed": len(results)
        }), 200
    except Exception as e:
        logger.error(f"Error in /moderate/batch: {str(e)}")
        return jsonify({"error": f"Batch processing failed: {str(e)}"}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check API"""
    try:
        test_text = "Hello world"
        model.predict(test_text)
        return jsonify({
            "status": "healthy",
            "model_loaded": True,
            "model_used": "original"
        }), 200
    except Exception as e:
        logger.error(f"Error in /health: {str(e)}")
        return jsonify({"status": "unhealthy", "error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
