#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SANAD NLU Router — Web Test Interface

Run: py web_test.py
Then open: http://127.0.0.1:5000
"""

import os
import sys
import json
from pathlib import Path

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

# Add scripts directory to path so we can import the router
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from flask import Flask, render_template, request, jsonify
from nlu_router import route
from response_templates import (
    SANADIntent, RESPONSE_TEMPLATES, format_response, extract_slots,
    get_followup_question, ALL_INTENTS
)

app = Flask(__name__, template_folder='templates')


@app.route("/")
def index():
    return render_template('index.html')


@app.route("/test", methods=["POST"])
def test():
    data = request.get_json(force=True) or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400
    try:
        result = route(text)
        return jsonify({
            "intent": result.get("intent"),
            "source": result.get("source"),
            "conf": result.get("conf"),
            "detail": result.get("detail", ""),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/template", methods=["POST"])
def template():
    """Generate response using Response Templates."""
    data = request.get_json(force=True) or {}
    intent_str = data.get("intent", "").strip()
    slots = data.get("slots", {}) or {}
    backend_result = data.get("backend_result", {}) or {}

    if not intent_str:
        return jsonify({"error": "No intent provided"}), 400

    try:
        intent = SANADIntent(intent_str)
    except ValueError:
        return jsonify({"error": f"Invalid intent: {intent_str}"}), 400

    try:
        response = format_response(intent, slots, backend_result)
        return jsonify({
            "intent": intent.value,
            "response": response,
            "slots_used": slots,
            "backend_result": backend_result
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/intents", methods=["GET"])
def intents():
    """Get list of all supported intents with their templates."""
    result = []
    for intent in ALL_INTENTS:
        template = RESPONSE_TEMPLATES.get(intent)
        if template:
            result.append({
                "intent": intent.value,
                "has_template": True,
                "required_slots": list(template.required_slots),
                "optional_slots": list(template.optional_slots),
                "has_followup": template.followup is not None,
                "template_preview": template.template[:100] + "..." if len(template.template) > 100 else template.template
            })
        else:
            result.append({
                "intent": intent.value,
                "has_template": False
            })
    return jsonify({"intents": result})


if __name__ == "__main__":
    print("Starting SANAD NLU test interface...")
    print("Open: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)