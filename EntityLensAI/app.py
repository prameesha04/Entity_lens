import hashlib
import html
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import streamlit as st
# pyrefly: ignore [missing-import]
from rapidfuzz import fuzz, process


ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    from predict import run_entity_resolution, ResolutionResult
except ImportError:
    run_entity_resolution = None
    ResolutionResult = None

try:
    # pyrefly: ignore [missing-import]
    from explainability import (
        build_detailed_explanation_table,
        build_full_export_explanations,
        get_saved_model_thresholds,
    )
except ImportError:
    build_detailed_explanation_table = None
    build_full_export_explanations = None
    get_saved_model_thresholds = None

DATA_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "output"
SOURCE_COLUMNS = ["entity_id", "business_name", "business_address", "country"]
OUTPUT_FILES = [
    OUTPUT_DIR / "candidate_pairs.tsv",
    OUTPUT_DIR / "matching_results.tsv",
    OUTPUT_DIR / "match_explanations.tsv",
]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Outfit:wght@500;600;700;800&display=swap');

:root {
    --background: #071326;
    --secondary: #0D1B30;
    --card: #122440;
    --card-inner: #0B192E;
    --border: #29415F;
    --accent: #3B82F6;
    --cyan: #38BDF8;
    --text: #F8FAFC;
    --muted: #B8C9E0;
    --success: #10B981;
    --warning: #F59E0B;
    --danger: #EF4444;
    --candidate: #F59E0B;
    --no-match: #64748B;
}

/* Base resets & typography */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--background) !important;
    color: var(--text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    overflow-x: hidden;
}

/* Ensure icons don't break due to universal font-family overrides */
[data-testid="stAppViewContainer"] *:not([data-testid="stIconMaterial"]):not([class*="material-symbols"]):not([class*="material-icons"]):not([class*="icon"]):not(svg) {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    letter-spacing: -0.01em;
}

[data-testid="stIconMaterial"], [class*="material-symbols"], [class*="material-icons"] {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}

[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"], [data-testid="stToolbar"],
[data-testid="stDeployButton"], #MainMenu, footer {
    display: none !important;
    visibility: hidden !important;
}

[data-testid="stHeader"] {
    display: none !important;
}

.block-container {
    max-width: 1260px;
    padding: 1.5rem 1.75rem 3.5rem;
}

h1, h2, h3, h4, h5, h6 {
    color: var(--text) !important;
    font-family: 'Outfit', 'Inter', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
}

p, label, [data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
    font-size: 15px;
    line-height: 1.6;
}

/* Top App Header */
.app-header {
    align-items: center;
    background: linear-gradient(135deg, rgba(13, 27, 48, 0.95) 0%, rgba(18, 36, 64, 0.85) 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    display: flex;
    justify-content: space-between;
    margin: 0 auto 20px;
    max-width: 1260px;
    padding: 16px 24px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    backdrop-filter: blur(12px);
}
.brand-group {
    display: flex;
    flex-direction: column;
}
.brand-title {
    color: var(--text);
    font-family: 'Outfit', sans-serif;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -0.02em;
}
.brand-tagline {
    color: var(--cyan);
    font-size: 13px;
    font-weight: 500;
    margin-top: 2px;
    letter-spacing: 0.02em;
    text-transform: uppercase;
}

/* Status Chips and Badges */
.status-chip, .badge {
    border-radius: 9999px;
    display: inline-flex;
    align-items: center;
    font-size: 12px;
    font-weight: 700;
    padding: 5px 12px;
    white-space: nowrap;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.status-ok, .badge-match {
    background: rgba(16, 185, 129, 0.15) !important;
    color: #34D399 !important;
    border: 1px solid #059669 !important;
}
.status-missing, .badge-none {
    background: rgba(148, 163, 184, 0.12) !important;
    color: #94A3B8 !important;
    border: 1px solid #334155 !important;
}
.badge-multiple {
    background: rgba(56, 189, 248, 0.15) !important;
    color: #38BDF8 !important;
    border: 1px solid #0284C7 !important;
}
.badge-candidate {
    background: rgba(245, 158, 11, 0.15) !important;
    color: #FBBF24 !important;
    border: 1px solid #D97706 !important;
}
.badge-rejected {
    background: rgba(239, 68, 68, 0.15) !important;
    color: #F87171 !important;
    border: 1px solid #DC2626 !important;
}

/* Custom Navigation Pill Bar */
div[data-testid="stRadio"] {
    background: #0D1B30 !important;
    border: 1px solid var(--border) !important;
    border-radius: 9999px !important;
    padding: 6px 10px !important;
    margin: 0 auto 28px !important;
    width: fit-content !important;
    max-width: 100% !important;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.4) !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"] {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 4px !important;
    justify-content: center !important;
    align-items: center !important;
}
div[data-testid="stRadio"] label {
    background: transparent !important;
    border-radius: 9999px !important;
    padding: 7px 16px !important;
    cursor: pointer !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    border: 1px solid transparent !important;
    color: var(--muted) !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}
div[data-testid="stRadio"] label:hover {
    color: var(--text) !important;
    background: rgba(59, 130, 246, 0.12) !important;
}
div[data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-color: #38BDF8 !important;
    box-shadow: 0 2px 14px rgba(56, 189, 248, 0.35) !important;
}
div[data-testid="stRadio"] input[type="radio"] {
    display: none !important;
}
div[data-testid="stRadio"] div[data-testid="stMarkdownContainer"] p {
    margin: 0 !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    color: inherit !important;
}

/* Hero Section Styles */
.hero-container {
    position: relative;
    background: linear-gradient(180deg, rgba(13, 27, 48, 0.9) 0%, rgba(7, 19, 38, 0.98) 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 56px 40px 48px;
    margin: 10px auto 32px;
    text-align: center;
    box-shadow: 0 16px 48px rgba(0, 0, 0, 0.5);
    overflow: hidden;
}
.hero-network-bg {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    opacity: 0.35;
    pointer-events: none;
    z-index: 1;
}
.network-svg {
    width: 100%;
    height: 100%;
    object-fit: cover;
}
.hero-badge {
    position: relative;
    z-index: 2;
    display: inline-block;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: var(--cyan);
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 6px 14px;
    border-radius: 9999px;
    margin-bottom: 18px;
}
.hero-brand {
    position: relative;
    z-index: 2;
    font-family: 'Outfit', sans-serif !important;
    font-size: 52px !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
    color: #FFFFFF !important;
    margin: 0 0 10px !important;
    line-height: 1.15 !important;
}
.hero-headline {
    position: relative;
    z-index: 2;
    background: linear-gradient(90deg, #38BDF8, #60A5FA, #818CF8, #38BDF8);
    background-size: 250% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradient-flow 6s ease-in-out infinite;
    font-family: 'Outfit', sans-serif;
    font-size: 32px;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0 0 18px;
}
.hero-description {
    position: relative;
    z-index: 2;
    color: var(--muted) !important;
    font-size: 17px !important;
    line-height: 1.7 !important;
    max-width: 820px;
    margin: 0 auto;
}

/* Animations */
@keyframes gradient-flow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes float-node {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-6px); }
}
@keyframes pulse-ring {
    0%, 100% { r: 6px; opacity: 0.6; }
    50% { r: 10px; opacity: 0.9; }
}
.network-node {
    animation: float-node 5s ease-in-out infinite;
}
.network-pulse {
    animation: pulse-ring 3.5s ease-in-out infinite;
    transform-origin: center;
}

@media (prefers-reduced-motion: reduce) {
    .hero-headline {
        animation: none !important;
        background: none !important;
        -webkit-text-fill-color: var(--cyan) !important;
        color: var(--cyan) !important;
    }
    .network-node, .network-pulse {
        animation: none !important;
    }
    .feature-card:hover, .pipeline-card:hover, .guide-card:hover {
        transform: none !important;
    }
}

/* Feature Cards Grid */
.feature-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px 22px;
    height: 100%;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.feature-card:hover {
    transform: translateY(-3px);
    border-color: var(--cyan);
    box-shadow: 0 8px 28px rgba(7, 19, 38, 0.6);
}
.feature-icon {
    font-size: 28px;
    margin-bottom: 14px;
}
.feature-title {
    font-family: 'Outfit', sans-serif;
    color: var(--text);
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 8px;
}
.feature-copy {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.6;
}

/* 5-Step Pipeline Grid */
.pipeline-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin: 16px 0 28px;
}
.pipeline-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    position: relative;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.pipeline-card:not(:last-child)::after {
    color: var(--cyan);
    content: '→';
    font-size: 18px;
    font-weight: 700;
    position: absolute;
    right: -10px;
    top: 50%;
    transform: translateY(-50%);
    z-index: 3;
}
.pipeline-card:hover {
    border-color: var(--accent);
    transform: translateY(-2px);
}
.pipeline-step-num {
    color: var(--cyan);
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 4px;
}
.pipeline-step-title {
    color: var(--text);
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 4px;
}
.pipeline-step-desc {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.45;
}

/* Instructions Step Cards */
.instructions-header {
    background: var(--secondary);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 24px;
}
.instructions-header h2 {
    font-size: 24px !important;
    margin: 0 0 6px !important;
}
.instructions-header p {
    margin: 0 !important;
    font-size: 15px !important;
}
.guide-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 12px;
    transition: border-color 0.2s ease;
}
.guide-card:hover {
    border-color: var(--cyan);
}
.guide-step-tag {
    color: var(--cyan);
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 4px;
}
.guide-title {
    color: var(--text);
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 6px;
}
.guide-desc {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.6;
}
.guide-desc code {
    background: var(--secondary);
    color: var(--cyan);
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 13px;
    border: 1px solid var(--border);
}

/* Role Cards in Instructions */
.role-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    height: 100%;
}
.role-badge {
    color: var(--cyan);
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
}
.role-title {
    color: var(--text);
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 8px;
}
.role-copy {
    color: var(--muted);
    font-size: 13.5px;
    line-height: 1.6;
}

/* Status explanation cards */
.status-explain-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    height: 100%;
}
.status-explain-header {
    margin-bottom: 10px;
}
.status-explain-title {
    color: var(--text);
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 6px;
}
.status-explain-copy {
    color: var(--muted);
    font-size: 13.5px;
    line-height: 1.55;
}
.probability-disclaimer {
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 20px 0;
}
.disclaimer-title {
    color: var(--warning);
    font-size: 14px;
    font-weight: 700;
    margin-bottom: 4px;
}
.disclaimer-copy {
    color: var(--muted);
    font-size: 13.5px;
    line-height: 1.55;
}

/* Standard Metric Card */
[data-testid="stMetric"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 18px 20px !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2) !important;
}
[data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
[data-testid="stMetricValue"] {
    color: var(--text) !important;
    font-size: 26px !important;
    font-weight: 700 !important;
}

/* Record cards */
.record-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    min-height: 175px;
    padding: 20px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
}
.record-name {
    color: var(--text);
    font-size: 18px;
    font-weight: 700;
    margin: 8px 0;
}
.record-meta {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.6;
    overflow-wrap: anywhere;
}

/* Pipeline Step Cards in Overview */
.step-grid {
    align-items: stretch;
    display: grid;
    gap: 10px;
    grid-template-columns: repeat(4, minmax(0, 1fr));
}
.step-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    min-height: 108px;
    padding: 14px;
    position: relative;
}
.step-card:not(:nth-child(4n))::after {
    color: var(--cyan);
    content: '→';
    font-size: 18px;
    font-weight: 700;
    position: absolute;
    right: -10px;
    top: 32px;
    z-index: 2;
}
.step-number { color: var(--cyan); font-size: 12px; font-weight: 800; }
.step-title { color: var(--text); font-size: 14px; font-weight: 700; margin: 4px 0; }
.step-copy { color: var(--muted); font-size: 13px; line-height: 1.4; }
.step-final { background: rgba(16, 185, 129, 0.1); border-color: rgba(16, 185, 129, 0.35); }

/* File Uploader Redesign & Bug Fix */
[data-testid="stFileUploader"] {
    background-color: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 18px !important;
    margin-bottom: 14px !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2) !important;
}
[data-testid="stFileUploader"] > label {
    color: var(--text) !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    margin-bottom: 8px !important;
}
[data-testid="stFileUploader"] section {
    background-color: var(--card-inner) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 10px !important;
    padding: 20px 14px !important;
    transition: all 0.2s ease !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: var(--cyan) !important;
    background-color: rgba(56, 189, 248, 0.04) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] {
    color: var(--muted) !important;
    font-size: 13px !important;
}
/* Ensure upload icon ligature does not create duplicate 'uploadUpload' text */
[data-testid="stFileUploaderDropzoneInstructions"] span:not([data-testid="stIconMaterial"]) {
    color: var(--muted) !important;
}
[data-testid="stFileUploader"] button {
    background: #0D1B30 !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 7px 16px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
[data-testid="stFileUploader"] button:hover {
    background: var(--accent) !important;
    border-color: var(--cyan) !important;
    color: #FFFFFF !important;
}

/* Dataframe containers */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    background: var(--card) !important;
    overflow-x: auto !important;
}

/* Form inputs & selectboxes */
div[data-testid="stTextInput"] input,
div[data-testid="stSelectbox"] [data-baseweb="select"] {
    background: var(--secondary) !important;
    border-color: var(--border) !important;
    border-radius: 9px !important;
    color: var(--text) !important;
}

/* Alert styling overrides */
div[data-testid="stAlert"] {
    background-color: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
}
div[data-testid="stAlert"] p {
    color: var(--text) !important;
}

/* Expanders */
div[data-testid="stExpander"] {
    background-color: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

/* Buttons */
button[kind="primary"] {
    background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 8px 18px !important;
    box-shadow: 0 4px 14px rgba(56, 189, 248, 0.25) !important;
    transition: all 0.2s ease !important;
}
button[kind="primary"]:hover {
    background: linear-gradient(135deg, #60A5FA 0%, #2563EB 100%) !important;
    box-shadow: 0 6px 20px rgba(56, 189, 248, 0.4) !important;
    transform: translateY(-1px) !important;
}
button[kind="secondary"] {
    background: var(--card) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    padding: 8px 18px !important;
    transition: all 0.2s ease !important;
}
button[kind="secondary"]:hover {
    background: var(--secondary) !important;
    border-color: var(--accent) !important;
    color: var(--cyan) !important;
}

/* Footer */
.app-footer {
    border-top: 1px solid var(--border);
    margin-top: 48px;
    padding-top: 24px;
    text-align: center;
}
.footer-title {
    color: var(--text);
    font-family: 'Outfit', sans-serif;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 4px;
}
.footer-copy {
    color: var(--muted);
    font-size: 13.5px;
    margin-bottom: 6px;
}
.footer-meta {
    color: var(--cyan);
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

/* Warnings and Explanations */
.soft-warning {
    background: rgba(245, 158, 11, 0.1);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 12px;
    color: var(--warning);
    line-height: 1.5;
    margin: 8px 0 20px;
    padding: 14px 18px;
}
.explanation {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.55;
    padding: 6px 0;
}

/* Responsive Media Queries */
@media (max-width: 1024px) {
    .block-container { padding-left: 1.25rem; padding-right: 1.25rem; }
    .hero-container { padding: 40px 24px 36px; }
    .hero-brand { font-size: 42px !important; }
    .hero-headline { font-size: 26px; }
    .pipeline-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .pipeline-card:not(:last-child)::after { content: none; }
}

@media (max-width: 768px) {
    div[data-testid="stRadio"] { width: 100% !important; border-radius: 16px !important; }
    div[data-testid="stRadio"] > div[role="radiogroup"] { justify-content: flex-start !important; }
    .step-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .step-card:not(:nth-child(4n))::after { content: none; }
    .pipeline-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-container { padding: 32px 18px 28px; }
    .hero-brand { font-size: 34px !important; }
    .hero-headline { font-size: 22px; }
}

@media (max-width: 480px) {
    .app-header { flex-direction: column; align-items: flex-start; gap: 12px; }
    .step-grid { grid-template-columns: 1fr; }
    .pipeline-grid { grid-template-columns: 1fr; }
    .hero-brand { font-size: 28px !important; }
    .hero-headline { font-size: 19px; }
    .hero-description { font-size: 15px !important; }
}
"""



@st.cache_data
def load_df(path):
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t")


@st.cache_data
def get_test_source1():
    return load_df(DATA_DIR / "test" / "test_source1.tsv")


@st.cache_data
def get_test_source2():
    return load_df(DATA_DIR / "test" / "test_source2.tsv")


@st.cache_data
def get_test_source3():
    return load_df(DATA_DIR / "test" / "test_source3.tsv")


@st.cache_data
def get_candidate_pairs():
    return load_df(OUTPUT_DIR / "candidate_pairs.tsv")


@st.cache_data
def get_matching_results():
    return load_df(OUTPUT_DIR / "matching_results.tsv")


@st.cache_data
def get_match_explanations():
    return load_df(OUTPUT_DIR / "match_explanations.tsv")


@st.cache_data
def get_validation_metrics():
    return load_df(OUTPUT_DIR / "validation_metrics.tsv")


@st.cache_data
def get_test_metrics():
    return load_df(OUTPUT_DIR / "test_metrics.tsv")


@st.cache_data
def get_training_stats():
    source1 = load_df(DATA_DIR / "train" / "train_source1.tsv")
    source2 = load_df(DATA_DIR / "train" / "train_source2.tsv")
    source3 = load_df(DATA_DIR / "train" / "train_source3.tsv")
    ground_truth = load_df(DATA_DIR / "train" / "train_ground_truth.tsv")
    return {
        "train_source1": len(source1),
        "train_source2": len(source2),
        "train_source3": len(source3),
        "train_match_count": int(ground_truth["matched_entity_ids"].fillna("").astype(str).str.contains("S").sum()),
        "train_no_match_count": int((ground_truth["matched_entity_ids"].fillna("").astype(str).str.strip() == "").sum()),
    }


def parse_ids(value):
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [item.strip() for item in text.split(",") if item.strip()]


def missing_files(paths: Sequence[Path], command: str) -> bool:
    """Report missing inputs with the command that creates them."""
    missing = [path for path in paths if not path.is_file()]
    for path in missing:
        st.error(f"Required file missing: `{path}`. Run `{command}` to create it.")
    return bool(missing)


def render_badge(label: str, kind: str = "none") -> None:
    """Render a compact decision-state badge."""
    st.markdown(
        f'<span class="badge badge-{html.escape(kind)}">{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )


def render_kpi(
    column: Any,
    label: str,
    value: str,
    help_text: str,
    delta: str | None = None,
    delta_color: str = "normal",
) -> None:
    """Render one data-derived metric with a tooltip."""
    column.metric(label, value, delta=delta, delta_color=delta_color, help=help_text)


NAV_PAGES = [
    "Home",
    "Upload & Match",
    "Match Explorer",
    "Overview",
    "Model Insights",
    "Dataset Insights",
    "Instructions",
]


def navigate_to(page: str) -> None:
    """Safely queue a page navigation without directly modifying instantiated widget keys."""
    st.session_state["pending_navigation"] = page


def render_header() -> None:
    """Render the brand and current output status."""
    outputs_loaded = all(path.is_file() for path in OUTPUT_FILES)
    status_class = "status-ok" if outputs_loaded else "status-missing"
    status_text = "Outputs loaded" if outputs_loaded else "Outputs missing"
    st.markdown(
        f"""
        <header class="app-header">
            <div class="brand-group">
                <div class="brand-title">🔎 EntityLens AI</div>
                <div class="brand-tagline">Explainable Business Entity Resolution Platform</div>
            </div>
            <div class="header-badges">
                <span class="status-chip {status_class}">{status_text}</span>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_home() -> None:
    """Render the animated landing page with hero, pipeline, and feature highlights."""
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-network-bg">
                <svg viewBox="0 0 800 220" fill="none" xmlns="http://www.w3.org/2000/svg" class="network-svg">
                    <line x1="100" y1="70" x2="260" y2="40" stroke="#29415F" stroke-width="1.5" stroke-dasharray="4 4" opacity="0.6"/>
                    <line x1="260" y1="40" x2="400" y2="110" stroke="#3B82F6" stroke-width="1.5" opacity="0.5"/>
                    <line x1="400" y1="110" x2="540" y2="60" stroke="#29415F" stroke-width="1.5" stroke-dasharray="4 4" opacity="0.6"/>
                    <line x1="540" y1="60" x2="700" y2="120" stroke="#38BDF8" stroke-width="1.5" opacity="0.5"/>
                    <line x1="260" y1="40" x2="540" y2="60" stroke="#29415F" stroke-width="1" opacity="0.3"/>
                    <line x1="100" y1="70" x2="400" y2="110" stroke="#29415F" stroke-width="1" opacity="0.3"/>
                    <line x1="400" y1="110" x2="700" y2="120" stroke="#29415F" stroke-width="1" opacity="0.3"/>
                    <circle cx="100" cy="70" r="6" fill="#3B82F6" class="network-node"/>
                    <circle cx="260" cy="40" r="5" fill="#38BDF8" class="network-node"/>
                    <circle cx="400" cy="110" r="8" fill="#3B82F6" class="network-pulse"/>
                    <circle cx="540" cy="60" r="5" fill="#38BDF8" class="network-node"/>
                    <circle cx="700" cy="120" r="6" fill="#3B82F6" class="network-node"/>
                </svg>
            </div>
            <div class="hero-badge">Enterprise Entity Resolution Engine</div>
            <h1 class="hero-brand">EntityLens AI</h1>
            <div class="hero-headline">Discover Connections. Resolve Identities.</div>
            <p class="hero-description">
                An explainable AI-powered business entity resolution platform that identifies corresponding organizations
                across fragmented datasets using machine learning, similarity intelligence, and transparent decision rules.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hero Navigation Action Buttons
    action_col1, action_col2, _ = st.columns([1.5, 1.5, 3.5], gap="medium")
    with action_col1:
        st.button(
            "Start Matching ➔",
            key="home_start_matching_btn",
            type="primary",
            use_container_width=True,
            on_click=navigate_to,
            args=("Upload & Match",),
        )
    with action_col2:
        st.button(
            "How It Works 💡",
            key="home_how_it_works_btn",
            use_container_width=True,
            on_click=navigate_to,
            args=("Instructions",),
        )

    st.write("")
    st.write("")

    # Feature Cards Section
    st.markdown("### Core Capabilities")
    feat_col1, feat_col2, feat_col3 = st.columns(3, gap="medium")

    with feat_col1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🧠</div>
                <div class="feature-title">Intelligent Matching</div>
                <div class="feature-copy">
                    High-recall character n-gram TF-IDF blocking paired with calibrated LightGBM classification
                    and RapidFuzz multi-signal string analytics (Token Set, Ratio, Partial Ratio, WRatio).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with feat_col2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🔍</div>
                <div class="feature-title">Explainable Decisions</div>
                <div class="feature-copy">
                    Transparent 4-stage decision policy evaluating candidate confidence, probability margin,
                    similarity floor, and reciprocal ranking to explain every match or rejection.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with feat_col3:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📊</div>
                <div class="feature-title">Data Intelligence</div>
                <div class="feature-copy">
                    Consolidates fragmented customer, vendor, and partner registries with granular diagnostic
                    metrics, error tracking, distribution charts, and audit-ready TSV/CSV exports.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.write("")

    # End-to-End Pipeline Section
    st.markdown("### Visual Pipeline")
    pipeline_steps = [
        ("01", "Upload", "Multi-source CSV/TSV file ingestion for reference and target registries."),
        ("02", "Validate", "Automated schema verification, null checks, and ID collision screening."),
        ("03", "Match", "High-recall TF-IDF blocking, RapidFuzz scoring, and LightGBM inference."),
        ("04", "Explain", "4-stage decision policy audits margin, similarity floor, and reciprocity."),
        ("05", "Export", "Downloadable matching results, candidate pairs, and transparency reports."),
    ]
    p_cards = []
    for num, title, desc in pipeline_steps:
        p_cards.append(
            f'<div class="pipeline-card">'
            f'<div class="pipeline-step-num">{num}</div>'
            f'<div class="pipeline-step-title">{title}</div>'
            f'<div class="pipeline-step-desc">{desc}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="pipeline-grid">{"".join(p_cards)}</div>', unsafe_allow_html=True)

    st.write("")
    st.write("")

    # Footer
    st.markdown(
        """
        <footer class="app-footer">
            <div class="footer-title">EntityLens AI</div>
            <div class="footer-copy">
                Explainable Business Entity Resolution Platform · Built with Streamlit, LightGBM, and RapidFuzz
            </div>
            <div class="footer-meta">
                Deterministic Offline Benchmarks · High Recall TF-IDF Blocking · Live Interactive Explanations
            </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def render_instructions() -> None:
    """Render the comprehensive step-by-step instructions and operational guide."""
    st.markdown(
        """
        <div class="instructions-header">
            <h2>Platform Instructions & Operating Guide</h2>
            <p>
                Learn how to prepare input datasets, execute live AI entity resolution, audit prediction explanations,
                and interpret model-generated decision states.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action button to jump straight to Upload & Match
    action_col, _ = st.columns([2, 4])
    with action_col:
        st.button(
            "Go to Upload & Match ➔",
            key="instructions_goto_upload_btn",
            type="primary",
            use_container_width=True,
            on_click=navigate_to,
            args=("Upload & Match",),
        )

    st.write("")

    # Step by Step Process
    st.markdown("### Step-by-Step Resolution Process")
    steps = [
        ("Step 1", "Prepare three CSV or TSV files", "Format your golden master records and incoming noisy registries as standard comma-separated or tab-separated text files."),
        ("Step 2", "Ensure required schema exists", "Every file must include the four required columns: <code>entity_id</code>, <code>business_name</code>, <code>business_address</code>, and <code>country</code>."),
        ("Step 3", "Upload Source 1, Source 2, and Source 3", "Navigate to <strong>Upload & Match</strong> and upload Source 1 (Reference) along with Source 2 (Target) and Source 3 (Target)."),
        ("Step 4", "Review validation messages", "The automated validator checks row counts, missing fields, column alignment, and verifies there are no cross-source entity_id collisions between Source 2 and Source 3."),
        ("Step 5", "Click Run Entity Resolution", "Once validation passes, click <strong>Run Entity Resolution</strong>. A live 6-stage execution tracker monitors candidate blocking, feature extraction, scoring, and decision rules."),
        ("Step 6", "Explore matches, probabilities, and explanations", "Switch to <strong>Match Explorer</strong> to search reference entities, inspect candidate pairs, review probability scores, and examine why records were Accepted or Rejected."),
        ("Step 7", "Download matching results and transparency reports", "Export standardized TSV or CSV files for <code>matching_results</code>, <code>candidate_pairs</code>, <code>match_explanations</code>, and the full <code>decision_breakdown</code> audit report."),
    ]

    for num, title, body in steps:
        st.markdown(
            f"""
            <div class="guide-card">
                <div class="guide-step-tag">{num}</div>
                <div class="guide-title">{title}</div>
                <div class="guide-desc">{body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("### Dataset Roles & Architecture")
    role_col1, role_col2, role_col3 = st.columns(3, gap="medium")
    with role_col1:
        st.markdown(
            """
            <div class="role-card">
                <div class="role-badge">Source 1 · Reference</div>
                <div class="role-title">Golden Master Record</div>
                <div class="role-copy">
                    The primary reference standard (e.g. verified corporate registry, master customer database).
                    External records from Source 2 and Source 3 are evaluated and resolved against this dataset.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with role_col2:
        st.markdown(
            """
            <div class="role-card">
                <div class="role-badge">Source 2 · Target</div>
                <div class="role-title">Noisy Target Catalog A</div>
                <div class="role-copy">
                    First external incoming registry (e.g. vendor or partner catalog). Contains real-world noise
                    such as corporate abbreviations (LLC, Inc, Corp), transposed characters, and punctuation variations.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with role_col3:
        st.markdown(
            """
            <div class="role-card">
                <div class="role-badge">Source 3 · Target</div>
                <div class="role-title">Noisy Target Catalog B</div>
                <div class="role-copy">
                    Second incoming registry (e.g. regional subsidiary list or transactional ledger). Contains
                    overlapping or complementary business records with different entity ID namespaces.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("### Required Schema & Example Input Table")
    st.caption("Each file must contain these four columns (column names are case-sensitive):")

    example_data = pd.DataFrame([
        {
            "entity_id": "S1_0001",
            "business_name": "Apex Global Solutions Inc",
            "business_address": "100 Innovation Way, Suite 400",
            "country": "USA",
        },
        {
            "entity_id": "S1_0002",
            "business_name": "Nordic Marine Logistics AB",
            "business_address": "Hamngatan 14, Stockholm",
            "country": "SWE",
        },
        {
            "entity_id": "S1_0003",
            "business_name": "Kestrel BioPharmaceuticals Ltd",
            "business_address": "45 Harwell Science Park",
            "country": "GBR",
        },
    ])
    st.dataframe(example_data, hide_index=True, width="stretch")

    st.write("")
    st.markdown("### Match Decision States")
    state_col1, state_col2, state_col3 = st.columns(3, gap="medium")
    with state_col1:
        st.markdown(
            """
            <div class="status-explain-card status-card-accepted">
                <div class="status-explain-header">
                    <span class="badge badge-match">ACCEPTED</span>
                </div>
                <div class="status-explain-title">Passed All 4 Criteria</div>
                <div class="status-explain-copy">
                    The candidate pair satisfied the probability threshold (≥ 0.20), exceeded the margin threshold (≥ 0.12)
                    over alternative candidates, met the name similarity floor (≥ 65.0%), and maintained reciprocal top ranking.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with state_col2:
        st.markdown(
            """
            <div class="status-explain-card status-card-rejected">
                <div class="status-explain-header">
                    <span class="badge badge-none">REJECTED</span>
                </div>
                <div class="status-explain-title">Failed Guardrails</div>
                <div class="status-explain-copy">
                    Candidate pair was retrieved by TF-IDF blocking but failed one or more decision checks—such as
                    inadequate similarity score, insufficient probability, or being outranked by a stronger candidate.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with state_col3:
        st.markdown(
            """
            <div class="status-explain-card status-card-review">
                <div class="status-explain-header">
                    <span class="badge badge-candidate">REVIEW-WORTHY</span>
                </div>
                <div class="status-explain-title">Borderline Candidate</div>
                <div class="status-explain-copy">
                    The model assigned high probability (≥ 50.0%) but the pair was rejected by heuristic rules
                    (e.g. low string similarity floor or close margin tie). Recommended for human-in-the-loop review.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown(
        """
        <div class="probability-disclaimer">
            <div class="disclaimer-title">⚠️ Important: Statistical Probability vs. Ground Truth</div>
            <div class="disclaimer-copy">
                Confidence scores displayed in EntityLens AI are model-generated statistical probabilities
                produced by LightGBM gradient boosted decision trees and RapidFuzz multi-signal similarity metrics.
                While highly calibrated, they represent algorithmic confidence based on trained patterns rather than
                absolute factual guarantees. High-stakes records should be verified via the Match Explorer.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def candidate_counts(candidate_pairs: pd.DataFrame) -> pd.Series:
    """Count candidate IDs for each reference entity."""
    return candidate_pairs["candidate_entity_ids"].apply(lambda value: len(parse_ids(value)))


def render_pipeline_steps() -> None:
    """Render the matching workflow as responsive steps."""
    steps = [
        ("01", "Source records", "Compare the reference against both incoming sources."),
        ("02", "TF-IDF blocking", "Keep likely pairs using character n-gram cosine similarity."),
        ("03", "RapidFuzz features", "Score names, addresses, character strings, and country."),
        ("04", "LightGBM", "Estimate whether each candidate pair refers to one entity."),
        ("05", "Margin check", "Require separation from the next candidate in that source."),
        ("06", "Reciprocal check", "Confirm each candidate also ranks the reference record."),
        ("07", "Match or no match", "Keep zero, one, or one match from each target source."),
        ("08", "Explainable result", "Show accepted records and why each decision was made."),
    ]
    cards = []
    for index, (number, title, description) in enumerate(steps):
        final_class = " step-final" if index == len(steps) - 1 else ""
        cards.append(
            f'<div class="step-card{final_class}">'
            f'<div class="step-number">{number}</div>'
            f'<div class="step-title">{html.escape(title)}</div>'
            f'<div class="step-copy">{html.escape(description)}</div>'
            "</div>"
        )
    st.markdown(f'<div class="step-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_overview() -> None:
    """Render output KPIs, pipeline stages, distribution, and downloads."""
    st.subheader("Overview")
    required = OUTPUT_FILES[:2]
    if missing_files(required, "python src/run_pipeline.py"):
        return

    pairs = get_candidate_pairs()
    results = get_matching_results()
    if results.empty:
        st.info("The matching results contain no Source 1 records yet.")
        return

    source1_count = len(results)
    candidate_average = float(candidate_counts(pairs).mean()) if not pairs.empty else 0.0
    result_lookup = {
        str(row["source1_entity_id"]): parse_ids(row["matched_entity_ids"])
        for _, row in results.iterrows()
    }
    match_counts = [len(result_lookup.get(entity_id, [])) for entity_id in results["source1_entity_id"].astype(str)]
    total_matches = sum(match_counts)
    matched_records = sum(count > 0 for count in match_counts)
    no_match_records = source1_count - matched_records
    no_match_share = no_match_records / source1_count

    st.markdown("#### Test-set decisions")
    columns = st.columns(5)
    render_kpi(columns[0], "Source 1 records", f"{source1_count:,}", "Source 1 records represented in the matching results output.")
    render_kpi(columns[1], "Avg. candidates / record", f"{candidate_average:.1f}", "Mean number of candidate IDs listed per Source 1 record.")
    render_kpi(columns[2], "Matched IDs", f"{total_matches:,}", "Total accepted Source 2 and Source 3 IDs.")
    render_kpi(columns[3], "Records with a match", f"{matched_records:,}", "Number of Source 1 records with at least one accepted ID.")
    render_kpi(columns[4], "No match", f"{no_match_records:,}", "Records with no accepted match, including their share of all Source 1 records.", delta=f"{no_match_share:.1%} of records", delta_color="off")

    if no_match_records == 0:
        train_truth_path = DATA_DIR / "train" / "train_ground_truth.tsv"
        if train_truth_path.is_file():
            train_truth = load_df(train_truth_path)
            empty_share = (
                train_truth["matched_entity_ids"].fillna("").astype(str).str.strip().eq("").mean()
                if not train_truth.empty
                else 0.0
            )
            comparison = f" The training ground truth has {empty_share:.1%} empty matches."
        else:
            comparison = " Compare the threshold with the empty-match share in the training ground truth."
        st.markdown(
            "<div class='soft-warning'><strong>Every record received a match.</strong> "
            "Check whether the match threshold is too permissive." + comparison + "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Resolution pipeline")
    render_pipeline_steps()

    counts_frame = pd.DataFrame({"Matched IDs": ["0", "1", "2", "3+"], "Source 1 records": [
        sum(count == 0 for count in match_counts),
        sum(count == 1 for count in match_counts),
        sum(count == 2 for count in match_counts),
        sum(count >= 3 for count in match_counts),
    ]})
    st.markdown("#### Matches per Source 1 record")
    st.bar_chart(
        counts_frame.set_index("Matched IDs")["Source 1 records"],
        x_label="Accepted IDs per Source 1 record",
        y_label="Number of Source 1 records",
        width="stretch",
    )

    st.markdown("#### Export results")
    download_columns = st.columns(2)
    for column, label, path in (
        (download_columns[0], "Download matching results", OUTPUT_DIR / "matching_results.tsv"),
        (download_columns[1], "Download candidate pairs", OUTPUT_DIR / "candidate_pairs.tsv"),
    ):
        if path.is_file():
            column.download_button(
                label,
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/tab-separated-values",
                width="stretch",
            )


def record_label(entity_id: str, record_lookup: Mapping[str, Mapping[str, Any]]) -> str:
    """Format a searchable Source 1 option with its name and ID."""
    record = record_lookup.get(str(entity_id))
    if record is None:
        return str(entity_id)
    return f"{record['business_name']}  ·  {entity_id}"


def render_record_card(
    title: str,
    record: Mapping[str, Any],
    badge_label: str | None = None,
    badge_kind: str = "none",
) -> None:
    """Render one business record in a compact panel."""
    if badge_label:
        badge = f'<span class="badge badge-{badge_kind}">{html.escape(badge_label)}</span>'
    else:
        badge = ""
    st.markdown(
        f"""
        <section class="record-card">
            <div class="record-meta">{html.escape(title)} {badge}</div>
            <div class="record-name">{html.escape(str(record.get('business_name', '')))}</div>
            <div class="record-meta">ID: {html.escape(str(record.get('entity_id', '')))}<br>
            {html.escape(str(record.get('business_address', '')))}<br>
            {html.escape(str(record.get('country', '')))}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def matched_records_table(
    entity_ids: Sequence[str],
    record_lookups: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> pd.DataFrame:
    """Build a table for accepted or candidate target records with arbitrary entity IDs."""
    rows = []
    for entity_id in entity_ids:
        eid = str(entity_id)
        if eid in record_lookups.get("Source 2", {}):
            source = "Source 2"
        elif eid in record_lookups.get("Source 3", {}):
            source = "Source 3"
        elif eid.startswith("S2_"):
            source = "Source 2"
        else:
            source = "Source 3"
        record = record_lookups.get(source, {}).get(eid)
        if record is not None:
            rows.append({
                "Source": source,
                "Entity ID": eid,
                "Business Name": record.get("business_name", ""),
                "Address": record.get("business_address", ""),
                "Country": record.get("country", ""),
            })
    return pd.DataFrame(rows, columns=["Source", "Entity ID", "Business Name", "Address", "Country"])


def build_candidate_inspection_table(
    source1_id: str,
    candidate_ids: Sequence[str],
    matched_ids: Sequence[str],
    record_lookups: Mapping[str, Mapping[str, Mapping[str, Any]]],
    features_df: pd.DataFrame | None,
    explanation_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build a detailed candidate inspection table showing model features, probability, decision, and rejection reason."""
    rows = []
    matched_set = set(str(mid) for mid in matched_ids)

    # Pre-index features_df and explanation_df for fast row lookups
    feat_lookup = {}
    if features_df is not None and not features_df.empty:
        s1_feats = features_df[features_df["source1_entity_id"].astype(str) == str(source1_id)]
        for _, frow in s1_feats.iterrows():
            feat_lookup[str(frow["candidate_entity_id"])] = frow

    exp_lookup = {}
    if explanation_df is not None and not explanation_df.empty:
        s1_exps = explanation_df[explanation_df["source1_entity_id"].astype(str) == str(source1_id)]
        for _, erow in s1_exps.iterrows():
            m_id = str(erow.get("matched_entity_id", "")).strip()
            if m_id:
                exp_lookup[m_id] = erow

    for cid in candidate_ids:
        cid_str = str(cid)
        is_accepted = cid_str in matched_set

        # Determine target source
        if cid_str in record_lookups.get("Source 2", {}):
            csource = "Source 2"
        elif cid_str in record_lookups.get("Source 3", {}):
            csource = "Source 3"
        elif cid_str.startswith("S2_"):
            csource = "Source 2"
        else:
            csource = "Source 3"

        crecord = record_lookups.get(csource, {}).get(cid_str, {})
        cname = crecord.get("business_name", "—")

        frow = feat_lookup.get(cid_str)
        erow = exp_lookup.get(cid_str)

        prob_val = None
        if frow is not None and "probability" in frow and pd.notna(frow["probability"]):
            prob_val = float(frow["probability"])
        elif erow is not None and "model_probability" in erow and pd.notna(erow["model_probability"]) and str(erow["model_probability"]).strip():
            prob_val = float(erow["model_probability"])

        name_sim_val = None
        if frow is not None and "name_token_set_ratio" in frow and pd.notna(frow["name_token_set_ratio"]):
            name_sim_val = float(frow["name_token_set_ratio"])
        elif erow is not None and "name_similarity" in erow and pd.notna(erow["name_similarity"]) and str(erow["name_similarity"]).strip():
            name_sim_val = float(erow["name_similarity"])

        addr_sim_val = None
        if frow is not None and "address_token_set_ratio" in frow and pd.notna(frow["address_token_set_ratio"]):
            addr_sim_val = float(frow["address_token_set_ratio"])
        elif erow is not None and "address_similarity" in erow and pd.notna(erow["address_similarity"]) and str(erow["address_similarity"]).strip():
            addr_sim_val = float(erow["address_similarity"])

        country_agree_val = None
        if frow is not None and "country_match" in frow and pd.notna(frow["country_match"]):
            country_agree_val = "Yes" if int(frow["country_match"]) == 1 else "No"
        elif erow is not None and "country_match" in erow and pd.notna(erow["country_match"]) and str(erow["country_match"]).strip():
            country_agree_val = "Yes" if int(erow["country_match"]) == 1 else "No"

        if is_accepted:
            decision = "Accepted"
            reason = "Passed all criteria (probability, margin, similarity, reciprocal)"
        else:
            decision = "Rejected"
            if prob_val is not None and prob_val < 0.20:
                reason = f"Probability ({prob_val:.1%}) below threshold (20.0%)"
            elif name_sim_val is not None and name_sim_val < 65.0:
                reason = f"Name similarity ({name_sim_val:.1f}%) below threshold (65.0%)"
            elif prob_val is not None:
                reason = "Outranked by candidate with higher probability or failed reciprocal check"
            else:
                reason = "Did not meet match criteria"

        rows.append({
            "Candidate ID": cid_str,
            "Source": csource,
            "Business Name": cname,
            "Name Sim": f"{name_sim_val:.1f}%" if name_sim_val is not None else "—",
            "Address Sim": f"{addr_sim_val:.1f}%" if addr_sim_val is not None else "—",
            "Country Match": country_agree_val if country_agree_val is not None else "—",
            "Model Probability": f"{prob_val:.1%}" if prob_val is not None else "—",
            "Decision": decision,
            "Decision Note": reason,
        })

    return pd.DataFrame(rows)


def render_explorer() -> None:
    """Search Source 1 and explain both accepted and rejected decisions in Live or Demo mode."""
    st.subheader("Match Explorer")

    live_result = st.session_state.get("resolution_result")
    s1_uploaded = st.session_state.get("validated_source1_df")
    s2_uploaded = st.session_state.get("validated_source2_df")
    s3_uploaded = st.session_state.get("validated_source3_df")

    is_live_mode = (
        live_result is not None
        and s1_uploaded is not None
        and s2_uploaded is not None
        and s3_uploaded is not None
    )

    if is_live_mode:
        st.info("🟢 **Data Mode: Live Uploaded Dataset** — Exploring entity resolution matches from your uploaded datasets.")
        source1 = s1_uploaded
        source2 = s2_uploaded
        source3 = s3_uploaded
        results = live_result.matching_results
        pairs = live_result.candidate_pairs
        explanation_df = live_result.match_explanations
        candidate_features_df = live_result.candidate_features
    else:
        st.info("🔵 **Data Mode: Demo Dataset** — Displaying pre-computed reference matches. Upload and match datasets in 'Upload & Match' to explore live results.")
        required = [
            DATA_DIR / "test" / "test_source1.tsv",
            DATA_DIR / "test" / "test_source2.tsv",
            DATA_DIR / "test" / "test_source3.tsv",
            DATA_DIR / "test" / "test_ground_truth.tsv",
            OUTPUT_DIR / "matching_results.tsv",
            OUTPUT_DIR / "candidate_pairs.tsv",
        ]
        if missing_files(required, "python src/run_pipeline.py"):
            return

        source1 = get_test_source1()
        results = get_matching_results()
        pairs = get_candidate_pairs()
        source2 = get_test_source2()
        source3 = get_test_source3()
        explanation_df = get_match_explanations()
        candidate_features_df = load_df(OUTPUT_DIR / "candidate_features.tsv")

    if source1.empty:
        st.info("Source 1 has no records to search.")
        return

    source1_lookup = {str(row["entity_id"]): row.to_dict() for _, row in source1.iterrows()}
    source2_lookup = {str(row["entity_id"]): row.to_dict() for _, row in source2.iterrows()}
    source3_lookup = {str(row["entity_id"]): row.to_dict() for _, row in source3.iterrows()}
    record_lookups = {"Source 2": source2_lookup, "Source 3": source3_lookup}

    search_col, select_col = st.columns([1.2, 1.8], gap="medium")
    with search_col:
        query = st.text_input(
            "Search Source 1 businesses",
            placeholder="Type a business name or ID…",
            help="Suggestions use RapidFuzz similarity against Source 1 names.",
            key="explorer_query",
        )

    if query.strip():
        # Check exact entity ID match
        exact_id_matches = source1[source1["entity_id"].astype(str).str.lower() == query.strip().lower()]
        if not exact_id_matches.empty:
            suggestions_frame = exact_id_matches
        else:
            names = source1["business_name"].fillna("").astype(str).tolist()
            with st.spinner("Finding closest Source 1 records…"):
                suggestions = process.extract(query, names, scorer=fuzz.WRatio, limit=10)
            suggested_positions = list(dict.fromkeys(position for _, _, position in suggestions))
            suggestions_frame = source1.iloc[suggested_positions] if suggested_positions else source1.head(10)
    else:
        suggestions_frame = source1.head(50)

    with select_col:
        selected_id = st.selectbox(
            "Select Source 1 record",
            suggestions_frame["entity_id"].astype(str).tolist(),
            format_func=lambda entity_id: record_label(entity_id, source1_lookup),
            key="explorer_selected_s1",
        )

    selected_record = source1_lookup.get(str(selected_id), {})
    result_rows = results[results["source1_entity_id"].astype(str) == str(selected_id)]
    result_ids = parse_ids(result_rows.iloc[0]["matched_entity_ids"]) if not result_rows.empty else []
    candidate_rows = pairs[pairs["source1_entity_id"].astype(str) == str(selected_id)]
    candidate_ids = parse_ids(candidate_rows.iloc[0]["candidate_entity_ids"]) if not candidate_rows.empty else []

    if len(result_ids) == 0:
        badge_label, badge_kind = "NO MATCH", "none"
    elif len(result_ids) == 1:
        badge_label, badge_kind = "MATCH", "match"
    else:
        badge_label, badge_kind = "MULTIPLE MATCHES", "multiple"

    left, right = st.columns([0.9, 1.5], gap="large")
    with left:
        render_record_card("SOURCE 1 · REFERENCE", selected_record)
    with right:
        st.markdown("#### Resolution decision")
        render_badge(badge_label, badge_kind)
        st.write("")
        accepted = matched_records_table(result_ids, record_lookups)
        if accepted.empty:
            st.warning("⚠️ **No confident match found.** No candidate met the decision criteria (probability, similarity, and reciprocal checks).")
        else:
            st.dataframe(accepted, hide_index=True, width="stretch")

        if not explanation_df.empty and "final_decision" in explanation_df.columns:
            explanations = explanation_df[
                (explanation_df["source1_entity_id"].astype(str) == str(selected_id))
                & (explanation_df["final_decision"] == "MATCH")
            ]
            for _, explanation in explanations.iterrows():
                country_agrees = pd.to_numeric(explanation.get("country_match", ""), errors="coerce")
                country_text = "countries agree" if country_agrees == 1 else "countries differ"
                probability = explanation.get("model_probability", "")
                probability_text = (
                    f"model probability {float(probability):.1%}"
                    if pd.notna(probability) and str(probability).strip()
                    else "model probability unavailable"
                )
                st.markdown(
                    f"<div class='explanation'><strong>{html.escape(str(explanation['matched_source']))}</strong>: "
                    f"name similarity {float(explanation['name_similarity']):.1f}%, "
                    f"address similarity {float(explanation['address_similarity']):.1f}%, "
                    f"{country_text}, {probability_text}.</div>",
                    unsafe_allow_html=True,
                )

    if candidate_ids:
        with st.expander(f"Candidate Records Considered by Model ({len(candidate_ids)})", expanded=(len(result_ids) == 0)):
            st.markdown(
                "<p style='color: var(--muted); font-size: 14px; margin-bottom: 8px;'>"
                "All candidate records generated via TF-IDF character n-gram blocking, showing pairwise similarities, "
                "LightGBM match probability, transparent condition checks (Probability, Margin, Similarity, Reciprocal), "
                "final decision, and explicit rejection reason."
                "</p>",
                unsafe_allow_html=True,
            )

            # Retrieve active saved thresholds
            active_thresholds = (
                get_saved_model_thresholds(
                    project_root=ROOT,
                    processing_info=live_result.processing_info if is_live_mode and live_result else None,
                )
                if get_saved_model_thresholds is not None
                else {
                    "probability_threshold": 0.20,
                    "margin_threshold": 0.12,
                    "similarity_threshold": 65.0,
                }
            )

            # Build detailed explanation table
            if build_detailed_explanation_table is not None:
                cand_inspection_df = build_detailed_explanation_table(
                    source1_id=str(selected_id),
                    candidate_ids=candidate_ids,
                    matched_ids=result_ids,
                    record_lookups=record_lookups,
                    features_df=candidate_features_df,
                    explanation_df=explanation_df,
                    thresholds=active_thresholds,
                )
            else:
                cand_inspection_df = build_candidate_inspection_table(
                    source1_id=str(selected_id),
                    candidate_ids=candidate_ids,
                    matched_ids=result_ids,
                    record_lookups=record_lookups,
                    features_df=candidate_features_df,
                    explanation_df=explanation_df,
                )

            # Review-worthy filtering
            cand_filter_col1, cand_filter_col2 = st.columns([1.5, 2.5], gap="medium")
            with cand_filter_col1:
                cand_status_filter = st.selectbox(
                    "Filter candidate pairs",
                    options=[
                        "All candidates",
                        "Accepted only",
                        "Rejected only",
                        "High probability but rejected by rules (Review-worthy)",
                    ],
                    key="explorer_cand_status_filter",
                )

            display_cand_df = cand_inspection_df.copy()
            if cand_status_filter == "Accepted only":
                display_cand_df = display_cand_df[display_cand_df["Decision"] == "Accepted"]
            elif cand_status_filter == "Rejected only":
                display_cand_df = display_cand_df[display_cand_df["Decision"] == "Rejected"]
            elif cand_status_filter == "High probability but rejected by rules (Review-worthy)":
                if "_high_prob_rejected" in display_cand_df.columns:
                    display_cand_df = display_cand_df[display_cand_df["_high_prob_rejected"] == True]
                else:
                    display_cand_df = display_cand_df[display_cand_df["Decision"] == "Rejected"]

            with cand_filter_col2:
                review_count = int(cand_inspection_df["_high_prob_rejected"].sum()) if "_high_prob_rejected" in cand_inspection_df.columns else 0
                if review_count > 0:
                    st.warning(f"⚠️ **{review_count} review-worthy candidate(s) detected:** High model probability (≥50%) but rejected by heuristic rules.")
                else:
                    st.caption(f"Showing {len(display_cand_df)} of {len(cand_inspection_df)} candidates considered.")

            # Drop internal sorting columns before display
            visible_cols = [c for c in display_cand_df.columns if not c.startswith("_")]
            st.dataframe(display_cand_df[visible_cols], hide_index=True, width="stretch")

            # Compact decision breakdown callout for selected candidate
            st.markdown(
                f"<div style='font-size: 13px; color: var(--muted); background: var(--card); padding: 8px 12px; border-radius: 8px; border: 1px solid var(--border); margin-top: 6px;'>"
                f"<strong>Saved decision threshold configuration:</strong> Probability Threshold = <code>{active_thresholds['probability_threshold']:.2f}</code> · "
                f"Margin Threshold = <code>{active_thresholds['margin_threshold']:.2f}</code> · "
                f"Name Similarity Floor = <code>{active_thresholds['similarity_threshold']:.1f}%</code> · Reciprocal Verification = <code>Required</code>"
                f"</div>",
                unsafe_allow_html=True,
            )


@st.cache_data(show_spinner=False)
def load_feature_importance(model_path: str, modified_time: float) -> pd.DataFrame:
    """Read saved importances or derive them from the serialized estimator."""
    path = Path(model_path)
    saved_path = OUTPUT_DIR / "feature_importance.tsv"
    if saved_path.is_file():
        return pd.read_csv(saved_path, sep="\t")
    if not path.is_file():
        return pd.DataFrame(columns=["Feature", "Importance"])

    with path.open("rb") as model_file:
        payload = pickle.load(model_file)
    model = payload.get("model")
    feature_names = payload.get("feature_columns", [])
    importance = getattr(model, "feature_importances_", None)
    if importance is None and getattr(model, "coef_", None) is not None:
        importance = np.abs(model.coef_).mean(axis=0)
    if importance is None:
        return pd.DataFrame(columns=["Feature", "Importance"])
    return pd.DataFrame({"Feature": feature_names, "Importance": np.asarray(importance).reshape(-1)})


def render_model() -> None:
    """Show saved thresholds, validation metrics, and feature importance."""
    st.subheader("Model Insights")
    validation_path = OUTPUT_DIR / "validation_metrics.tsv"
    if not validation_path.is_file():
        st.error(f"Validation metrics missing: `{validation_path}`. Run `python src/run_pipeline.py`.")
        validation = pd.DataFrame()
    else:
        validation = get_validation_metrics()

    metrics = validation.sort_values(
        [column for column in ("f05", "precision", "probability_threshold") if column in validation.columns],
        ascending=[False, False, True][:sum(column in validation.columns for column in ("f05", "precision", "probability_threshold"))],
    ) if not validation.empty else validation
    best = metrics.iloc[0] if not metrics.empty else None
    test_metrics = get_test_metrics()
    threshold_source = test_metrics.iloc[0] if not test_metrics.empty else best

    threshold_columns = st.columns(3)
    probability_threshold = threshold_source.get("probability_threshold") if threshold_source is not None else None
    margin_threshold = threshold_source.get("margin_threshold") if threshold_source is not None else None
    similarity_threshold = threshold_source.get("similarity_threshold") if threshold_source is not None else None
    threshold_columns[0].metric("Candidate probability threshold", f"{float(probability_threshold):.2f}" if pd.notna(probability_threshold) else "Not computed yet", help="Saved threshold used to accept a candidate probability.")
    threshold_columns[1].metric("Margin threshold", f"{float(margin_threshold):.2f}" if pd.notna(margin_threshold) else "Not computed yet", help="Minimum gap to the next candidate within the same source.")
    threshold_columns[2].metric("Name similarity threshold", f"{float(similarity_threshold):.1f}" if pd.notna(similarity_threshold) else "Not computed yet", help="Minimum saved name token similarity for an accepted match.")

    st.markdown("#### Held-out validation")
    metric_columns = st.columns(5)
    saved_macro_f05 = best.get("macro_f05") if best is not None and "macro_f05" in best else None
    metric_columns[0].metric("Macro F0.5", f"{float(saved_macro_f05):.3f}" if pd.notna(saved_macro_f05) else "Not computed yet", help="Only shown if a run saved this macro-average metric.")
    for column, label, key in (
        (metric_columns[1], "Global precision", "precision"),
        (metric_columns[2], "Global recall", "recall"),
        (metric_columns[3], "Global F0.5", "f05"),
        (metric_columns[4], "Candidate recall", "candidate_recall"),
    ):
        value = best.get(key) if best is not None and key in best else None
        column.metric(label, f"{float(value):.3f}" if pd.notna(value) else "Not computed yet", help="Saved metric from the held-out Source 1 entities.")

    model_path = OUTPUT_DIR / "entity_resolution_model.pkl"
    importance_path = OUTPUT_DIR / "feature_importance.tsv"
    importance = pd.DataFrame(columns=["Feature", "Importance"])
    if model_path.is_file() or importance_path.is_file():
        modified_time = model_path.stat().st_mtime if model_path.is_file() else 0
        with st.spinner("Loading saved feature importance…"):
            try:
                importance = load_feature_importance(str(model_path), modified_time)
            except (OSError, pickle.PickleError, EOFError, ValueError, AttributeError) as error:
                st.warning(f"Feature importance could not be loaded: {error}")
    if not importance.empty:
        st.markdown("#### Global feature importance (LightGBM)")
        st.caption("ℹ️ **Note:** Represents global tree split frequency across the training corpus, not individual per-prediction explanations.")
        importance = importance.sort_values("Importance", ascending=False)
        st.bar_chart(
            importance,
            x="Feature",
            y="Importance",
            x_label="Pairwise feature",
            y_label="Relative importance",
            width="stretch",
        )
    else:
        st.info("Feature importance is not available in the saved model or outputs.")

    if not validation.empty:
        st.markdown("#### Threshold evaluation")
        st.dataframe(validation, hide_index=True, width="stretch")
    if not test_metrics.empty:
        st.markdown("#### Final synthetic test metrics")
        st.dataframe(test_metrics, hide_index=True, width="stretch")

    # Offline Synthetic Error Analysis & Experiment Findings View
    st.markdown("---")
    st.markdown("#### Offline Error Analysis & Benchmark Findings")
    st.caption("🔬 **Offline Synthetic Experiments:** Empirical results from controlled validation and test experiments. Does not alter the deployed production model.")

    err_path = OUTPUT_DIR / "hybrid_error_analysis.csv"
    abl_path = OUTPUT_DIR / "ablation_results.csv"
    rob_path = OUTPUT_DIR / "robustness_results.csv"

    has_any_experiment_artifact = err_path.is_file() or abl_path.is_file() or rob_path.is_file()

    if has_any_experiment_artifact:
        exp_tab1, exp_tab2, exp_tab3 = st.tabs([
            "False-Negative Rejections",
            "Decision Rule Ablation",
            "Perturbation Robustness",
        ])

        with exp_tab1:
            if err_path.is_file():
                err_df = pd.read_csv(err_path)
                st.markdown(f"**Identified {len(err_df):,} True Matches Rejected by Existing Hybrid Rules:**")
                if "primary_rejection_reason" in err_df.columns:
                    rejection_counts = err_df["primary_rejection_reason"].value_counts().reset_index()
                    rejection_counts.columns = ["Primary Rejection Cause", "False Negative Count"]
                    st.dataframe(rejection_counts, hide_index=True, width="stretch")
                st.caption("Preview of rejected ground-truth matches and recorded scores:")
                st.dataframe(err_df.head(10), hide_index=True, width="stretch")
            else:
                st.info("ℹ️ False-negative error analysis artifact (`output/hybrid_error_analysis.csv`) not found. Run `python src/experiments.py`.")

        with exp_tab2:
            if abl_path.is_file():
                abl_df = pd.read_csv(abl_path)
                st.markdown("**Rule Ablation Study (Validation Fold - 400 Entities):**")
                disp_abl = abl_df[["Configuration", "precision", "recall", "f05", "macro_f05", "false_positives"]].copy()
                disp_abl.columns = ["Rule Configuration", "Precision", "Recall", "F0.5", "Macro F0.5", "False Positives"]
                st.dataframe(disp_abl, hide_index=True, width="stretch")
                st.caption("Finding: Strict similarity floor ($s \\ge 65.0$) accounts for 96%+ of all false negatives without precision benefit over $s=15.0$.")
            else:
                st.info("ℹ️ Ablation study artifact (`output/ablation_results.csv`) not found. Run `python src/experiments.py`.")

        with exp_tab3:
            if rob_path.is_file():
                rob_df = pd.read_csv(rob_path)
                st.markdown("**Controlled Synthetic Robustness Comparison:**")
                st.dataframe(rob_df, hide_index=True, width="stretch")
                st.caption("Key vulnerability: Missing business addresses cause recall to drop to ~50%, highlighting need for representative messy enterprise data.")
            else:
                st.info("ℹ️ Robustness evaluation artifact (`output/robustness_results.csv`) not found. Run `python src/experiments.py`.")
    else:
        st.info("ℹ️ No offline experiment artifacts found in `output/`. Run `python src/experiments.py` to generate error analysis, rule ablations, and robustness tables.")


def distribution_frame(values: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Bin text lengths into labeled ranges for a compact chart."""
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy()
    if len(numeric) == 0:
        return pd.DataFrame({"Length range": [], "Records": []})
    counts, edges = np.histogram(numeric, bins=min(bins, max(1, len(np.unique(numeric)))))
    labels = [f"{int(edges[index])}–{int(edges[index + 1])}" for index in range(len(counts))]
    return pd.DataFrame({"Length range": labels, "Records": counts})


def build_validation_checklist(
    source1: pd.DataFrame,
    pairs: pd.DataFrame,
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Check row coverage, duplicate IDs, source prefixes, and candidate membership."""
    pair_rows = {
        str(row["source1_entity_id"]): row
        for _, row in pairs.iterrows()
    }
    result_rows = {
        str(row["source1_entity_id"]): row
        for _, row in results.iterrows()
    }
    pair_id_counts = pairs["source1_entity_id"].astype(str).value_counts()
    result_id_counts = results["source1_entity_id"].astype(str).value_counts()
    checklist = []

    for source1_id in source1["entity_id"].astype(str):
        pair_row = pair_rows.get(source1_id)
        result_row = result_rows.get(source1_id)
        candidate_ids = parse_ids(pair_row["candidate_entity_ids"]) if pair_row is not None else []
        matched_ids = parse_ids(result_row["matched_entity_ids"]) if result_row is not None else []
        checklist.append({
            "Source 1 ID": source1_id,
            "Candidate row": "✅ PASS" if pair_row is not None and pair_id_counts.get(source1_id, 0) == 1 else "❌ FAIL",
            "Result row": "✅ PASS" if result_row is not None and result_id_counts.get(source1_id, 0) == 1 else "❌ FAIL",
            "No duplicate IDs": "✅ PASS" if len(candidate_ids) == len(set(candidate_ids)) and len(matched_ids) == len(set(matched_ids)) else "❌ FAIL",
            "Allowed source IDs": "✅ PASS" if all(entity_id.startswith(("S2_", "S3_")) for entity_id in candidate_ids + matched_ids) else "❌ FAIL",
            "Matches in candidates": "✅ PASS" if set(matched_ids).issubset(set(candidate_ids)) else "❌ FAIL",
        })
    return pd.DataFrame(checklist)


def render_dataset() -> None:
    """Render source quality summaries and output integrity checks."""
    st.subheader("Dataset Insights")
    required = [
        DATA_DIR / "train" / "train_source1.tsv",
        DATA_DIR / "train" / "train_source2.tsv",
        DATA_DIR / "train" / "train_source3.tsv",
        DATA_DIR / "train" / "train_ground_truth.tsv",
        DATA_DIR / "test" / "test_source1.tsv",
        DATA_DIR / "test" / "test_source2.tsv",
        DATA_DIR / "test" / "test_source3.tsv",
    ]
    if missing_files(required, "python src/generate_synthetic_data.py"):
        return

    with st.spinner("Loading source records…"):
        train_sources = [
            load_df(DATA_DIR / "train" / f"train_source{index}.tsv")
            for index in (1, 2, 3)
        ]
        test_sources = [get_test_source1(), get_test_source2(), get_test_source3()]
        ground_truth_tables = [
            ("Train", "Ground truth", load_df(DATA_DIR / "train" / "train_ground_truth.tsv")),
            ("Test", "Ground truth", load_df(DATA_DIR / "test" / "test_ground_truth.tsv")),
        ]
    names = ["Source 1", "Source 2", "Source 3"]
    row_counts = pd.DataFrame([
        {"Split": split, "Source": name, "Records": len(frame)}
        for split, frames in (("Train", train_sources), ("Test", test_sources))
        for name, frame in zip(names, frames)
    ])
    st.markdown("#### Source row counts")
    st.dataframe(row_counts, hide_index=True, width="stretch")

    missing_rows = []
    for split, frames in (("Train", train_sources), ("Test", test_sources)):
        for name, frame in zip(names, frames):
            for column in frame.columns:
                missing_rows.append({
                    "Split": split,
                    "Source": name,
                    "Column": column,
                    "Missing values": int(frame[column].isna().sum()),
                })
    for split, name, frame in ground_truth_tables:
        for column in frame.columns:
            missing_rows.append({
                "Split": split,
                "Source": name,
                "Column": column,
                "Missing values": int(frame[column].isna().sum()),
            })
    st.markdown("#### Missing values by column")
    st.dataframe(pd.DataFrame(missing_rows), hide_index=True, width="stretch")

    test_records = pd.concat(test_sources, ignore_index=True)
    countries = test_records["country"].fillna("Unknown").value_counts().head(10)
    country_frame = countries.rename_axis("Country").reset_index(name="Records")
    st.markdown("#### Top 10 test-set countries")
    st.bar_chart(country_frame, x="Country", y="Records", x_label="Country", y_label="Records", width="stretch")

    name_column, address_column = st.columns(2)
    with name_column:
        st.markdown("#### Business-name length")
        st.bar_chart(
            distribution_frame(test_records["business_name"].fillna("").astype(str).str.len()),
            x="Length range",
            y="Records",
            x_label="Characters per name",
            y_label="Records",
            width="stretch",
        )
    with address_column:
        st.markdown("#### Address length")
        st.bar_chart(
            distribution_frame(test_records["business_address"].fillna("").astype(str).str.len()),
            x="Length range",
            y="Records",
            x_label="Characters per address",
            y_label="Records",
            width="stretch",
        )

    st.markdown("#### Output validation")
    validation_files = [OUTPUT_DIR / "candidate_pairs.tsv", OUTPUT_DIR / "matching_results.tsv"]
    if missing_files(validation_files, "python src/run_pipeline.py"):
        return
    checklist = build_validation_checklist(
        test_sources[0],
        get_candidate_pairs(),
        get_matching_results(),
    )
    passed_rows = int(checklist.iloc[:, 1:].eq("✅ PASS").all(axis=1).sum())
    st.caption(f"Rows passing every check: {passed_rows:,} / {len(checklist):,}")
    st.dataframe(checklist, hide_index=True, width="stretch")


import io


def parse_uploaded_file(uploaded_file) -> tuple[pd.DataFrame | None, str | None]:
    """Parse CSV or TSV uploaded file safely into a pandas DataFrame."""
    if uploaded_file is None:
        return None, None
    try:
        filename = uploaded_file.name.lower()
        content = uploaded_file.getvalue()
        if not content or len(content.strip()) == 0:
            return None, f"File `{uploaded_file.name}` is empty."

        delimiter = "\t" if filename.endswith(".tsv") else ","
        df = pd.read_csv(
            io.BytesIO(content),
            sep=delimiter,
            dtype={"entity_id": str},
            keep_default_na=True,
        )
        if df.empty:
            return None, f"File `{uploaded_file.name}` contains no data rows."
        return df, None
    except Exception as e:
        return None, f"Failed to parse `{uploaded_file.name}`: {e}"


def validate_uploaded_source(df: pd.DataFrame, source_label: str) -> dict[str, Any]:
    """Validate schema, nulls, uniqueness, and completeness for an uploaded dataset."""
    errors = []
    warnings = []

    # 1. Required columns
    missing_cols = [col for col in SOURCE_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "record_count": len(df),
            "column_count": len(df.columns),
            "missing_names": 0,
            "missing_addresses": 0,
            "distinct_countries": 0,
        }

    # 2. entity_id checks
    entity_ids = df["entity_id"].astype(str).str.strip()
    blank_ids = (df["entity_id"].isna()) | (entity_ids == "") | (entity_ids.str.lower() == "nan")
    blank_id_count = int(blank_ids.sum())
    if blank_id_count > 0:
        errors.append(f"`entity_id` has {blank_id_count:,} null or blank values.")

    # Check duplicates within file
    duplicate_ids = df[df["entity_id"].duplicated(keep=False)]["entity_id"].unique()
    if len(duplicate_ids) > 0:
        sample_dups = ", ".join(str(x) for x in duplicate_ids[:5])
        errors.append(f"`entity_id` has {len(duplicate_ids):,} duplicate values (e.g. {sample_dups}).")

    # 3. business_name checks
    names = df["business_name"].fillna("").astype(str).str.strip()
    blank_names = (names == "") | (names.str.lower() == "nan")
    blank_name_count = int(blank_names.sum())
    if blank_name_count == len(df):
        errors.append("All records are missing `business_name`.")
    elif blank_name_count > 0:
        warnings.append(f"{blank_name_count:,} records are missing `business_name`.")

    # 4. business_address checks
    addresses = df["business_address"].fillna("").astype(str).str.strip()
    blank_addresses = (addresses == "") | (addresses.str.lower() == "nan")
    blank_address_count = int(blank_addresses.sum())
    if blank_address_count > 0:
        warnings.append(f"{blank_address_count:,} records have missing addresses (optional, but may reduce match quality).")

    # 5. country checks
    countries = df["country"].fillna("").astype(str).str.strip()
    distinct_countries = int(df["country"].dropna().nunique())

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "record_count": len(df),
        "column_count": len(df.columns),
        "missing_names": blank_name_count,
        "missing_addresses": blank_address_count,
        "distinct_countries": distinct_countries,
    }




def compute_file_sha256(file_obj) -> str | None:
    """Compute SHA-256 hash of uploaded file content for tamper-proof cache invalidation."""
    if file_obj is None:
        return None
    try:
        content = file_obj.getvalue()
        return hashlib.sha256(content).hexdigest()
    except Exception:
        return None


def get_configured_thresholds() -> dict[str, float]:
    """Retrieve calibrated decision thresholds from saved outputs, or fallback to matching_engine defaults."""
    test_metrics_path = OUTPUT_DIR / "test_metrics.tsv"
    if test_metrics_path.is_file():
        try:
            metrics_df = pd.read_csv(test_metrics_path, sep="\t")
            if not metrics_df.empty and "probability_threshold" in metrics_df.columns:
                row = metrics_df.iloc[0]
                return {
                    "probability_threshold": float(row["probability_threshold"]),
                    "margin_threshold": float(row.get("margin_threshold", 0.12)),
                    "similarity_threshold": float(row.get("similarity_threshold", 65.0)),
                }
        except Exception:
            pass

    return {
        "probability_threshold": 0.20,
        "margin_threshold": 0.12,
        "similarity_threshold": 65.0,
    }


def compute_live_execution_metrics(
    matching_df: pd.DataFrame,
    s2_ids: set[str],
    s3_ids: set[str],
) -> dict[str, int]:
    """Compute exact execution metrics from live matching results."""
    total_s1 = len(matching_df)
    s1_matched = 0
    s1_unmatched = 0
    total_pairs = 0
    s2_matches = 0
    s3_matches = 0

    for _, row in matching_df.iterrows():
        raw_val = str(row.get("matched_entity_ids", "")).strip()
        if not raw_val or raw_val == "nan":
            s1_unmatched += 1
            continue

        ids = [x.strip() for x in raw_val.split(",") if x.strip() and x != "nan"]
        if ids:
            s1_matched += 1
            total_pairs += len(ids)
            for mid in ids:
                if mid in s2_ids:
                    s2_matches += 1
                elif mid in s3_ids:
                    s3_matches += 1
                elif mid.startswith("S2_"):
                    s2_matches += 1
                elif mid.startswith("S3_"):
                    s3_matches += 1
                else:
                    s2_matches += 1
        else:
            s1_unmatched += 1

    return {
        "total_source1": total_s1,
        "matched_records": s1_matched,
        "unmatched_records": s1_unmatched,
        "total_pairs": total_pairs,
        "source2_matches": s2_matches,
        "source3_matches": s3_matches,
    }


def build_matching_display_table(
    matching_df: pd.DataFrame,
    s1_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build user-facing matching results table with Source 1 business names."""
    name_lookup = {}
    if s1_df is not None and "entity_id" in s1_df.columns and "business_name" in s1_df.columns:
        name_lookup = dict(zip(s1_df["entity_id"].astype(str), s1_df["business_name"].astype(str)))

    rows = []
    for _, row in matching_df.iterrows():
        sid = str(row.get("source1_entity_id", ""))
        raw_val = str(row.get("matched_entity_ids", "")).strip()
        ids = [x.strip() for x in raw_val.split(",") if x.strip() and x != "nan"]
        count = len(ids)
        if count == 0:
            status = "No Match"
        elif count == 1:
            status = "Matched (1)"
        else:
            status = f"Matched ({count})"

        rows.append({
            "Source1 Entity ID": sid,
            "Source1 Business Name": name_lookup.get(sid, "—"),
            "Predicted Matched IDs": ", ".join(ids) if ids else "—",
            "Match Count": count,
            "Match Status": status,
        })
    return pd.DataFrame(rows)


def render_upload_and_match() -> None:
    """Render dataset upload and validation tab with real ML inference execution."""
    st.subheader("Upload & Match")
    st.markdown(
        "<p style='margin-bottom: 24px;'>"
        "Entity resolution identifies and links duplicate or corresponding records representing the same real-world business entity "
        "across disparate, noisy sources. Upload <strong>Source 1 (Reference)</strong> along with target datasets "
        "<strong>Source 2</strong> and <strong>Source 3</strong> in CSV or TSV format to validate and execute AI-powered matching."
        "</p>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown("##### Source 1 — Reference")
        st.caption("Golden standard or primary reference dataset.")
        s1_file = st.file_uploader(
            "Upload Source 1 (Reference)",
            type=["csv", "tsv"],
            key="upload_source1",
            help="Required schema: entity_id, business_name, business_address, country",
        )

    with col2:
        st.markdown("##### Source 2 — Target")
        st.caption("First noisy incoming dataset.")
        s2_file = st.file_uploader(
            "Upload Source 2 (Target)",
            type=["csv", "tsv"],
            key="upload_source2",
            help="Required schema: entity_id, business_name, business_address, country",
        )

    with col3:
        st.markdown("##### Source 3 — Target")
        st.caption("Second noisy incoming dataset.")
        s3_file = st.file_uploader(
            "Upload Source 3 (Target)",
            type=["csv", "tsv"],
            key="upload_source3",
            help="Required schema: entity_id, business_name, business_address, country",
        )

    # Content-based fingerprint tracking in session_state
    uploaded_files = {"source1": s1_file, "source2": s2_file, "source3": s3_file}
    parsed_dfs: dict[str, pd.DataFrame | None] = {}
    validation_reports: dict[str, dict[str, Any]] = {}

    h1 = compute_file_sha256(s1_file)
    h2 = compute_file_sha256(s2_file)
    h3 = compute_file_sha256(s3_file)
    current_triplet_fingerprint = f"{h1}:{h2}:{h3}" if (h1 and h2 and h3) else None

    # Invalidate stale inference results if input triplet changes
    if st.session_state.get("inference_input_fingerprint") != current_triplet_fingerprint:
        if st.session_state.get("resolution_result") is not None:
            st.session_state["inputs_changed"] = True
        st.session_state["resolution_result"] = None
        st.session_state["inference_execution_time"] = None
        st.session_state["inference_input_fingerprint"] = current_triplet_fingerprint

    for source_key, file_obj in uploaded_files.items():
        state_df_key = f"validated_{source_key}_df"
        state_hash_key = f"validated_{source_key}_hash"
        current_hash = compute_file_sha256(file_obj)

        # Invalidate individual dataset if content changed
        if st.session_state.get(state_hash_key) != current_hash:
            st.session_state[state_df_key] = None
            st.session_state[state_hash_key] = current_hash

        if file_obj is not None:
            df, error_msg = parse_uploaded_file(file_obj)
            if error_msg:
                st.error(f"**{source_key.upper()} Error:** {error_msg}")
                validation_reports[source_key] = {"valid": False, "errors": [error_msg]}
                parsed_dfs[source_key] = None
                st.session_state[state_df_key] = None
            else:
                report = validate_uploaded_source(df, source_key)
                parsed_dfs[source_key] = df
                validation_reports[source_key] = report
                if report["valid"]:
                    st.session_state[state_df_key] = df
                else:
                    st.session_state[state_df_key] = None
        else:
            parsed_dfs[source_key] = None

    # Check cross-source entity_id collisions between Source 2 and Source 3
    cross_source_collision = False
    collision_ids = []
    if (
        parsed_dfs.get("source2") is not None
        and parsed_dfs.get("source3") is not None
        and "entity_id" in parsed_dfs["source2"].columns
        and "entity_id" in parsed_dfs["source3"].columns
    ):
        s2_ids = set(parsed_dfs["source2"]["entity_id"].astype(str).str.strip())
        s3_ids = set(parsed_dfs["source3"]["entity_id"].astype(str).str.strip())
        overlap = s2_ids & s3_ids
        if overlap:
            cross_source_collision = True
            collision_ids = sorted(list(overlap))
            msg = (
                f"Source 2 and Source 3 contain {len(collision_ids):,} identical `entity_id` values "
                f"(e.g. {', '.join(collision_ids[:5])}). Target entity IDs must be distinct."
            )
            validation_reports.setdefault("source2", {"errors": []})["errors"].append(msg)
            if "source2" in validation_reports:
                validation_reports["source2"]["valid"] = False
            if "source3" in validation_reports:
                validation_reports["source3"]["valid"] = False
            st.session_state["validated_source2_df"] = None
            st.session_state["validated_source3_df"] = None

    # Display dataset summaries & previews
    if any(f is not None for f in uploaded_files.values()):
        st.markdown("---")
        st.markdown("#### Uploaded Datasets Summary")

        for key, title in (
            ("source1", "Source 1 (Reference)"),
            ("source2", "Source 2 (Target)"),
            ("source3", "Source 3 (Target)"),
        ):
            file_obj = uploaded_files[key]
            if file_obj is None:
                continue

            report = validation_reports.get(key, {})
            df = parsed_dfs.get(key)
            is_valid = report.get("valid", False)

            with st.expander(
                f"{'✅' if is_valid else '❌'} {title} — {file_obj.name} ({len(df):,} rows)" if df is not None else f"❌ {title} — {file_obj.name}",
                expanded=True,
            ):
                if report.get("errors"):
                    for err in report["errors"]:
                        st.error(f"**Validation error:** {err}")
                if report.get("warnings"):
                    for warn in report["warnings"]:
                        st.warning(f"**Warning:** {warn}")

                if df is not None:
                    kpi_cols = st.columns(5)
                    kpi_cols[0].metric("Records", f"{report.get('record_count', len(df)):,}")
                    kpi_cols[1].metric("Columns", f"{report.get('column_count', len(df.columns)):,}")
                    kpi_cols[2].metric("Missing Names", f"{report.get('missing_names', 0):,}")
                    kpi_cols[3].metric("Missing Addresses", f"{report.get('missing_addresses', 0):,}")
                    kpi_cols[4].metric("Distinct Countries", f"{report.get('distinct_countries', 0):,}")

                    st.markdown("**First 5 records preview:**")
                    st.dataframe(df.head(5), hide_index=True, width="stretch")

    # Readiness & Action section
    st.markdown("---")
    st.markdown("#### Execution Status")

    all_uploaded = all(uploaded_files[k] is not None for k in ("source1", "source2", "source3"))
    all_valid = (
        all_uploaded
        and not cross_source_collision
        and all(validation_reports.get(k, {}).get("valid", False) for k in ("source1", "source2", "source3"))
    )

    model_path = ROOT / "output" / "entity_resolution_model.pkl"
    model_exists = model_path.is_file()

    if not all_uploaded:
        missing_names = [
            f"Source {i}"
            for i, k in ((1, "source1"), (2, "source2"), (3, "source3"))
            if uploaded_files[k] is None
        ]
        st.info(f"Please upload all three required datasets ({', '.join(missing_names)}) to enable entity resolution.")
    elif not all_valid:
        st.error("❌ **Dataset validation failed.** Please resolve the schema, duplicate, or ID collision errors highlighted above before proceeding.")
    elif not model_exists:
        st.error(
            f"❌ **Trained model artifact missing:** `{model_path}`.\n\n"
            "Please run `python src/run_pipeline.py` in your terminal to train and serialize the LightGBM model artifact before executing inference."
        )
    elif st.session_state.get("inputs_changed"):
        st.warning("⚠️ **Inputs changed — rerun required.** Uploaded files were modified after the previous run. Previous matching results have been invalidated. Click **Run Entity Resolution** below to execute with updated data.")
    elif st.session_state.get("resolution_result") is not None:
        st.success("🎉 **Entity resolution completed successfully.** Matching results and candidate pairs are displayed below.")
    else:
        st.success("✅ **Ready to run.** All datasets are valid and the model is loaded.")

    # Action button
    button_col, note_col = st.columns([1, 3])
    can_run = bool(all_valid and model_exists)
    with button_col:
        run_clicked = st.button(
            "Run Entity Resolution",
            disabled=not can_run,
            help="Executes candidate blocking, RapidFuzz feature extraction, LightGBM inference, and reciprocal decision logic.",
            width="stretch",
            type="primary" if can_run else "secondary",
        )
    with note_col:
        if can_run:
            st.caption("✨ *Ready to execute ML matching pipeline using the pre-trained LightGBM model.*")
        else:
            st.caption("⚠️ *Upload and validate all three datasets to enable entity resolution execution.*")

    # Execute real inference when button clicked
    if run_clicked and can_run:
        # Guard against duplicate concurrent executions
        if st.session_state.get("is_inferring", False):
            return
        st.session_state["is_inferring"] = True

        s1_df = st.session_state.get("validated_source1_df")
        s2_df = st.session_state.get("validated_source2_df")
        s3_df = st.session_state.get("validated_source3_df")

        if s1_df is None or s2_df is None or s3_df is None:
            st.error("Session state error: validated datasets not found. Please re-upload the files.")
            st.session_state["is_inferring"] = False
            return

        if run_entity_resolution is None:
            st.error("Inference module `src/predict.py` could not be imported.")
            st.session_state["is_inferring"] = False
            return

        thresholds = get_configured_thresholds()

        stage_names = {
            1: "Validating input datasets",
            2: "Generating candidate pairs (TF-IDF blocking)",
            3: "Extracting pairwise similarity features",
            4: "Running LightGBM inference",
            5: "Applying matching decisions & reciprocal rules",
            6: "Preparing resolution results",
        }

        try:
            with st.status("Executing Entity Resolution Pipeline…", expanded=True) as status_box:
                def on_stage_progress(stage_num: int, stage_desc: str) -> None:
                    label = stage_names.get(stage_num, stage_desc)
                    status_box.write(f"✓ **Stage {stage_num}/6:** {label}")

                start_time = time.perf_counter()
                result = run_entity_resolution(
                    source1_df=s1_df,
                    source2_df=s2_df,
                    source3_df=s3_df,
                    model_path=model_path,
                    probability_threshold=thresholds["probability_threshold"],
                    margin_threshold=thresholds["margin_threshold"],
                    similarity_threshold=thresholds["similarity_threshold"],
                    validate_output=True,
                    save_outputs=False,
                    progress_callback=on_stage_progress,
                )
                elapsed = time.perf_counter() - start_time
                status_box.update(label=f"Pipeline completed successfully in {elapsed:.2f}s!", state="complete", expanded=False)

            # Store in session_state
            st.session_state["resolution_result"] = result
            st.session_state["inference_execution_time"] = elapsed
            st.session_state["inference_input_fingerprint"] = current_triplet_fingerprint
            st.session_state["inputs_changed"] = False
            st.session_state["execution_error"] = None
        except Exception as exc:
            st.session_state["resolution_result"] = None
            st.session_state["inference_execution_time"] = None
            st.session_state["execution_error"] = str(exc)
            st.error(f"❌ **Inference execution encountered an issue:** {exc}")
            with st.expander("Technical details (for troubleshooting)", expanded=False):
                st.code(traceback.format_exc())
            return
        finally:
            st.session_state["is_inferring"] = False

    # Display dynamic results and downloads if resolution_result exists in session_state
    current_result = st.session_state.get("resolution_result")
    if current_result is not None:
        exec_time = st.session_state.get("inference_execution_time", 0.0)
        matching_df = current_result.matching_results

        s1_df_val = st.session_state.get("validated_source1_df")
        s2_df_val = st.session_state.get("validated_source2_df")
        s3_df_val = st.session_state.get("validated_source3_df")
        s2_id_set = set(s2_df_val["entity_id"].astype(str)) if s2_df_val is not None else set()
        s3_id_set = set(s3_df_val["entity_id"].astype(str)) if s3_df_val is not None else set()

        metrics_summary = compute_live_execution_metrics(matching_df, s2_id_set, s3_id_set)
        candidate_count = current_result.processing_info.get("candidate_pairs_count", 0)

        st.markdown("---")
        st.markdown("#### Execution Summary (Live Run)")
        st.success(f"🎉 **Entity resolution completed successfully in {exec_time:.2f} seconds!**")

        summary_cols = st.columns(6)
        summary_cols[0].metric("Reference Records", f"{metrics_summary['total_source1']:,}")
        summary_cols[1].metric("Records with Match", f"{metrics_summary['matched_records']:,}")
        summary_cols[2].metric("Records without Match", f"{metrics_summary['unmatched_records']:,}")
        summary_cols[3].metric("Total Matched Pairs", f"{metrics_summary['total_pairs']:,}")
        summary_cols[4].metric("Candidates Evaluated", f"{candidate_count:,}")
        summary_cols[5].metric("Execution Duration", f"{exec_time:.2f}s")

        sub_cols = st.columns(2)
        sub_cols[0].caption(f"• Matches from Source 2: **{metrics_summary['source2_matches']:,}**")
        sub_cols[1].caption(f"• Matches from Source 3: **{metrics_summary['source3_matches']:,}**")

        # Edge case notifications
        if candidate_count == 0:
            st.info("ℹ️ **Zero Candidates Generated:** No candidate pairs met TF-IDF blocking criteria. All Source 1 entities were safely recorded as unmatched.")
        elif metrics_summary["matched_records"] == 0:
            st.info("ℹ️ **No Confident Matches Found:** The model evaluated candidate pairs, but none passed the decision thresholds (probability ≥ 20.0%, margin ≥ 0.12, similarity ≥ 65.0%, and reciprocal checks).")

        st.markdown("#### Live Matching Results")
        results_display_df = build_matching_display_table(matching_df, s1_df_val)

        filter_col1, filter_col2 = st.columns([2, 1], gap="medium")
        with filter_col1:
            search_query = st.text_input(
                "Search live matching results",
                placeholder="Filter by Source 1 ID, business name, or matched target ID…",
                key="live_results_search",
            )
        with filter_col2:
            status_filter = st.selectbox(
                "Filter by match status",
                options=["All", "Matched Only", "No Match Only"],
                key="live_results_status_filter",
            )

        filtered_results_df = results_display_df.copy()
        if status_filter == "Matched Only":
            filtered_results_df = filtered_results_df[filtered_results_df["Match Count"] > 0]
        elif status_filter == "No Match Only":
            filtered_results_df = filtered_results_df[filtered_results_df["Match Count"] == 0]

        if search_query.strip():
            sq = search_query.strip().lower()
            mask = (
                filtered_results_df["Source1 Entity ID"].astype(str).str.lower().str.contains(sq, regex=False)
                | filtered_results_df["Source1 Business Name"].astype(str).str.lower().str.contains(sq, regex=False)
                | filtered_results_df["Predicted Matched IDs"].astype(str).str.lower().str.contains(sq, regex=False)
            )
            filtered_results_df = filtered_results_df[mask]

        st.caption(f"Showing {len(filtered_results_df):,} of {len(results_display_df):,} records")
        st.dataframe(filtered_results_df, hide_index=True, width="stretch")

        st.markdown("#### Export Results")
        st.caption("Download the live resolution outputs in TSV or CSV format. Offline reference outputs remain untouched.")

        dl_col1, dl_col2, dl_col3, dl_col4 = st.columns(4, gap="medium")
        with dl_col1:
            st.markdown("**Matching Results**")
            tsv_bytes = current_result.matching_results.to_csv(sep="\t", index=False).encode("utf-8")
            st.download_button(
                "📥 matching_results.tsv",
                data=tsv_bytes,
                file_name="matching_results.tsv",
                mime="text/tab-separated-values",
                key="dl_matching_tsv",
                width="stretch",
            )
            csv_bytes = current_result.matching_results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📄 matching_results.csv",
                data=csv_bytes,
                file_name="matching_results.csv",
                mime="text/csv",
                key="dl_matching_csv",
                width="stretch",
            )

        with dl_col2:
            st.markdown("**Candidate Pairs**")
            cand_tsv = current_result.candidate_pairs.to_csv(sep="\t", index=False).encode("utf-8")
            st.download_button(
                "📥 candidate_pairs.tsv",
                data=cand_tsv,
                file_name="candidate_pairs.tsv",
                mime="text/tab-separated-values",
                key="dl_candidate_tsv",
                width="stretch",
            )
            cand_csv = current_result.candidate_pairs.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📄 candidate_pairs.csv",
                data=cand_csv,
                file_name="candidate_pairs.csv",
                mime="text/csv",
                key="dl_candidate_csv",
                width="stretch",
            )

        with dl_col3:
            st.markdown("**Match Explanations**")
            exp_tsv = current_result.match_explanations.to_csv(sep="\t", index=False).encode("utf-8")
            st.download_button(
                "📥 match_explanations.tsv",
                data=exp_tsv,
                file_name="match_explanations.tsv",
                mime="text/tab-separated-values",
                key="dl_explanations_tsv",
                width="stretch",
            )
            exp_csv = current_result.match_explanations.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📄 match_explanations.csv",
                data=exp_csv,
                file_name="match_explanations.csv",
                mime="text/csv",
                key="dl_explanations_csv",
                width="stretch",
            )

        with dl_col4:
            st.markdown("**Decision Transparency**")
            # Build full detailed transparency table with all conditions & rejection reasons
            record_lookups_live = {
                "Source 2": {str(r["entity_id"]): r.to_dict() for _, r in s2_df_val.iterrows()} if s2_df_val is not None else {},
                "Source 3": {str(r["entity_id"]): r.to_dict() for _, r in s3_df_val.iterrows()} if s3_df_val is not None else {},
            }
            if build_full_export_explanations is not None:
                transparency_df = build_full_export_explanations(
                    matching_results=current_result.matching_results,
                    candidate_pairs=current_result.candidate_pairs,
                    candidate_features=current_result.candidate_features,
                    match_explanations=current_result.match_explanations,
                    record_lookups=record_lookups_live,
                    thresholds=get_saved_model_thresholds(ROOT, current_result.processing_info) if get_saved_model_thresholds else None,
                )
            else:
                transparency_df = current_result.match_explanations

            trans_tsv = transparency_df.to_csv(sep="\t", index=False).encode("utf-8")
            st.download_button(
                "📥 decision_breakdown.tsv",
                data=trans_tsv,
                file_name="decision_breakdown.tsv",
                mime="text/tab-separated-values",
                key="dl_transparency_tsv",
                width="stretch",
            )
            trans_csv = transparency_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📄 decision_breakdown.csv",
                data=trans_csv,
                file_name="decision_breakdown.csv",
                mime="text/csv",
                key="dl_transparency_csv",
                width="stretch",
            )



def main() -> None:
    """Configure and render the modern dark SaaS entity resolution platform."""
    st.set_page_config(
        page_title="EntityLens AI — Business Entity Resolution",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    render_header()

    # Process any pending navigation requested by buttons before instantiating the radio widget
    if st.session_state.get("pending_navigation"):
        target_page = st.session_state.pop("pending_navigation")
        if target_page in NAV_PAGES:
            st.session_state["main_nav_radio"] = target_page

    if "main_nav_radio" not in st.session_state or st.session_state["main_nav_radio"] not in NAV_PAGES:
        st.session_state["main_nav_radio"] = "Home"

    selected_page = st.radio(
        "Navigation",
        options=NAV_PAGES,
        key="main_nav_radio",
        horizontal=True,
        label_visibility="collapsed",
    )

    if selected_page == "Home":
        render_home()
    elif selected_page == "Upload & Match":
        render_upload_and_match()
    elif selected_page == "Match Explorer":
        render_explorer()
    elif selected_page == "Overview":
        render_overview()
    elif selected_page == "Model Insights":
        render_model()
    elif selected_page == "Dataset Insights":
        render_dataset()
    elif selected_page == "Instructions":
        render_instructions()


if __name__ == "__main__":
    main()

